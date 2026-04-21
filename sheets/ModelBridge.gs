/*************************************************************
 * ModelBridge.gs — Part 8 integration
 *
 * Replaces the in-sheet Poisson with projections from the
 * Python Flask API (mlb-model/api/app.py).
 *
 * Setup
 * -----
 * 1. Deploy mlb-model/api/app.py to Cloud Run / Render / etc.
 * 2. Add row to Config tab:  modelServiceUrl | https://your-service.run.app
 * 3. Run "MLB Edge → Refresh Model Projections" once daily after
 *    refreshing player stats and odds.
 * 4. Update PerGame_Edge!L2 formula to lookup Projections instead of
 *    computing POISSON_OVER locally:
 *       =IFERROR(VLOOKUP(A2&"|"&D2, Projections!A:C, 2, FALSE), "")
 *************************************************************/

function refreshModelProjections() {
  const c = getConfig();
  const serviceUrl = c.modelServiceUrl;
  if (!serviceUrl) {
    SpreadsheetApp.getActive().toast(
      'Add modelServiceUrl to Config tab first.', 'MLB Edge', 7
    );
    return;
  }

  const statsSheet = SpreadsheetApp.getActive().getSheetByName(TAB.STATS);
  const oddsSheet  = SpreadsheetApp.getActive().getSheetByName(TAB.ODDS);
  const watchSheet = SpreadsheetApp.getActive().getSheetByName(TAB.WATCHLIST);

  const statsLast  = statsSheet.getLastRow();
  const oddsLast   = oddsSheet.getLastRow();

  if (statsLast < 2 || oddsLast < 2) return;

  // Build playerId → stats lookup
  const statsData = statsSheet.getRange(2, 1, statsLast - 1, 12).getValues();
  const statsMap  = {};
  for (const row of statsData) {
    const [pid, , , G, , , , , , rateSoFar, mean30] = row;
    if (pid) statsMap[String(pid)] = { G: Number(G), rateSoFar: Number(rateSoFar), mean30: Number(mean30) };
  }

  // Build playerId → lineupSpot lookup
  const watchData  = watchSheet.getLastRow() > 1
    ? watchSheet.getRange(2, 1, watchSheet.getLastRow() - 1, 5).getValues()
    : [];
  const watchMap = {};
  for (const row of watchData) {
    const [pid, , , , spot] = row;
    if (pid) watchMap[String(pid)] = Number(spot) || 5;
  }

  // Build batch request from game-scope odds rows
  const oddsData = oddsSheet.getRange(2, 1, oddsLast - 1, 9).getValues();
  const requests = [];
  for (const row of oddsData) {
    const [src, scope, pidRaw, , gameId, line] = row;
    if (scope !== 'game') continue;
    const pid = String(pidRaw);
    if (!pid || !statsMap[pid]) continue;

    requests.push({
      playerId:      pid,
      gameId:        String(gameId),
      line:          Number(line),
      last30Mean:    statsMap[pid].mean30,
      lineupSpot:    watchMap[pid] || 5,
      parkFactor:    Number(c.parkFactorDefault) || 1.0,
      starterAdj:    Number(c.starterAdjDefault) || 1.0,
      overdispersion: Number(c.overdispersion)  || 1.30,
    });
  }

  if (!requests.length) {
    SpreadsheetApp.getActive().toast('No game-scope odds rows with known playerIds.', 'MLB Edge', 5);
    return;
  }

  // POST batch to Python API
  const payload = JSON.stringify({ scope: 'game', requests });
  const res = UrlFetchApp.fetch(`${serviceUrl}/predict/batch`, {
    method: 'post',
    contentType: 'application/json',
    payload,
    muteHttpExceptions: true,
  });

  if (res.getResponseCode() !== 200) {
    SpreadsheetApp.getActive().toast(
      `Model API error ${res.getResponseCode()}`, 'MLB Edge', 7
    );
    return;
  }

  const { results } = JSON.parse(res.getContentText());

  // Write to Projections tab (create if needed)
  const ss   = SpreadsheetApp.getActive();
  const proj = ss.getSheetByName('Projections') || ss.insertSheet('Projections');
  proj.clear();
  proj.getRange('A1:E1')
    .setValues([['key','modelOver','modelUnder','lambda','fetchedAt']])
    .setFontWeight('bold');

  const outRows = results
    .filter(r => !r.error)
    .map(r => [
      `${r.playerId}|${r.line}`,
      r.modelOver,
      r.modelUnder,
      r.lambda,
      new Date(),
    ]);

  if (outRows.length) {
    proj.getRange(2, 1, outRows.length, 5).setValues(outRows);
  }

  SpreadsheetApp.getActive().toast(
    `Projections: ${outRows.length} rows written.`, 'MLB Edge', 5
  );
}
