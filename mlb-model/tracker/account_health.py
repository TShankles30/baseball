import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime, date
from typing import Optional, Dict, Any, List

from tracker.db import get_session, BookStatusLog, WithdrawalLog


_STATUS_RECOMMENDATIONS = {
    'active': 'Book is active. Continue normal operations.',
    'limited': 'Book has limited your action. Use for line shopping only; avoid sharp bets.',
    'closed': 'Account closed. Withdraw remaining funds immediately if possible.',
}


def log_book_status(
    book: str,
    status: str,
    notes: Optional[str] = None,
) -> int:
    """
    Log a book's current status ('active', 'limited', 'closed').
    Returns the new log entry id.
    """
    valid_statuses = ('active', 'limited', 'closed')
    if status not in valid_statuses:
        raise ValueError(f'status must be one of {valid_statuses}, got: {status!r}')

    session = get_session()
    try:
        entry = BookStatusLog(
            book=book.lower(),
            status=status,
            notes=notes,
            logged_at=datetime.utcnow(),
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return entry.id
    finally:
        session.close()


def get_book_health(book: str) -> Dict[str, Any]:
    """
    Return health info for a single book.
    Returns dict:
      - book: str
      - current_status: str
      - limit_history: list of dicts (status, logged_at, notes)
      - recommended_action: str
      - days_since_last_change: int or None
    """
    session = get_session()
    try:
        rows = (
            session.query(BookStatusLog)
            .filter(BookStatusLog.book == book.lower())
            .order_by(BookStatusLog.logged_at.desc())
            .all()
        )

        if not rows:
            return {
                'book': book,
                'current_status': 'unknown',
                'limit_history': [],
                'recommended_action': 'No status recorded. Log book status first.',
                'days_since_last_change': None,
            }

        current = rows[0]
        current_status = current.status

        history = [
            {
                'status': r.status,
                'logged_at': r.logged_at.isoformat() if r.logged_at else None,
                'notes': r.notes,
            }
            for r in rows
        ]

        days_since = None
        if current.logged_at:
            delta = datetime.utcnow() - current.logged_at
            days_since = delta.days

        recommended_action = _STATUS_RECOMMENDATIONS.get(
            current_status,
            'Status unknown. Investigate before placing bets.'
        )

        return {
            'book': book,
            'current_status': current_status,
            'limit_history': history,
            'recommended_action': recommended_action,
            'days_since_last_change': days_since,
        }
    finally:
        session.close()


def offshore_withdrawal_tracker(
    book: str,
    amount_dollars: float,
    request_date: Any,  # date or datetime or str
    status: str,
) -> int:
    """
    Log a withdrawal request or update its status.
    status: 'pending', 'completed', or 'rejected'
    Returns the new log entry id.
    """
    valid_statuses = ('pending', 'completed', 'rejected')
    if status not in valid_statuses:
        raise ValueError(f'status must be one of {valid_statuses}, got: {status!r}')

    # Parse date
    if isinstance(request_date, str):
        try:
            request_date = datetime.strptime(request_date, '%Y-%m-%d')
        except ValueError:
            request_date = datetime.fromisoformat(request_date)
    elif isinstance(request_date, date) and not isinstance(request_date, datetime):
        request_date = datetime(request_date.year, request_date.month, request_date.day)

    completed_date = None
    days_to_complete = None
    if status == 'completed':
        completed_date = datetime.utcnow()
        days_to_complete = (completed_date - request_date).total_seconds() / 86400.0

    session = get_session()
    try:
        entry = WithdrawalLog(
            book=book.lower(),
            amount_dollars=float(amount_dollars),
            request_date=request_date,
            status=status,
            completed_date=completed_date,
            days_to_complete=round(days_to_complete, 1) if days_to_complete is not None else None,
        )
        session.add(entry)
        session.commit()
        session.refresh(entry)
        return entry.id
    finally:
        session.close()


def get_offshore_summary() -> Dict[str, Any]:
    """
    Return summary of all offshore withdrawal activity.

    Returns dict:
      - pending_withdrawals: list of dicts with book, amount_dollars, request_date, days_waiting
      - total_at_risk: total dollars in pending withdrawals
      - avg_days_to_withdrawal: average of completed withdrawal times
      - completed_count: count of completed withdrawals
      - rejected_count: count of rejected withdrawals
    """
    session = get_session()
    try:
        all_rows = session.query(WithdrawalLog).order_by(WithdrawalLog.request_date.desc()).all()

        pending = [r for r in all_rows if r.status == 'pending']
        completed = [r for r in all_rows if r.status == 'completed']
        rejected = [r for r in all_rows if r.status == 'rejected']

        now = datetime.utcnow()
        pending_list = []
        for r in pending:
            days_waiting = None
            if r.request_date:
                days_waiting = round((now - r.request_date).total_seconds() / 86400.0, 1)
            pending_list.append({
                'book': r.book,
                'amount_dollars': r.amount_dollars,
                'request_date': r.request_date.isoformat() if r.request_date else None,
                'days_waiting': days_waiting,
            })

        total_at_risk = sum(r.amount_dollars for r in pending if r.amount_dollars)

        completed_times = [
            r.days_to_complete for r in completed if r.days_to_complete is not None
        ]
        avg_days = round(sum(completed_times) / len(completed_times), 1) if completed_times else None

        return {
            'pending_withdrawals': pending_list,
            'total_at_risk': round(total_at_risk, 2),
            'avg_days_to_withdrawal': avg_days,
            'completed_count': len(completed),
            'rejected_count': len(rejected),
        }
    finally:
        session.close()


def health_dashboard() -> Dict[str, Any]:
    """
    Return a summary of all books' health status.

    Returns dict:
      - books: dict of book_name -> health info
      - active_count: int
      - limited_count: int
      - closed_count: int
      - withdrawal_summary: from get_offshore_summary()
    """
    session = get_session()
    try:
        # Get unique books
        rows = session.query(BookStatusLog.book).distinct().all()
        book_names = [r[0] for r in rows]
    finally:
        session.close()

    books_info = {}
    status_counts = {'active': 0, 'limited': 0, 'closed': 0, 'unknown': 0}

    for book in book_names:
        health = get_book_health(book)
        books_info[book] = health
        s = health.get('current_status', 'unknown')
        status_counts[s] = status_counts.get(s, 0) + 1

    withdrawal_summary = get_offshore_summary()

    return {
        'books': books_info,
        'active_count': status_counts.get('active', 0),
        'limited_count': status_counts.get('limited', 0),
        'closed_count': status_counts.get('closed', 0),
        'unknown_count': status_counts.get('unknown', 0),
        'total_books_tracked': len(book_names),
        'withdrawal_summary': withdrawal_summary,
        'generated_at': datetime.utcnow().isoformat(),
    }
