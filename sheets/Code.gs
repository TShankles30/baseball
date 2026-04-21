/*************************************************************
 * MLB H+R+RBI Edge — Apps Script
 * Tabs: Config, Watchlist, Games_Today, PlayerStats, Odds,
 *       PerGame_Edge, Season_Edge
 *************************************************************/

const TAB = {
  CONFIG: 'Config',
  WATCHLIST: 'Watchlist',
  GAMES: 'Games_Today',
  STATS: 'PlayerStats',
  ODDS: 'Odds',
  PERGAME: 'PerGame_Edge',
  SEASON: 'Season_Edge',
};

const MLB_BASE = 'https://statsapi.mlb.com/api/v1';
const DK_EVENTGROUP_MLB = 84240;
const FD_BASE = 'https://sbapi.ny.sportsbook.fanduel.com';
const FD_AK = 'FhMFpcPWXMeyZxOx';

const UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36';

/*************************************************************
 * MENU
 *************************************************************/
function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu('MLB Edge')
    .addItem('Refresh All', 'refreshAll')
    .addSeparator()
    .addItem('Refresh Schedule', 'refreshSchedule')
    .addItem('Refresh Player Stats', 'refreshPlayerStats')
    .addItem('Refresh DK Odds', 'refreshDKOdds')
    .addItem('Refresh FD Odds', 'refreshFDOdds')
    .addSeparator()
    .addItem('Seed Watchlist from Lineups', 'seedWatchlist')
    .addItem('Clear Auto-Scraped Odds', 'clearScrapedOdds')
    .addSeparator()
    .addItem('Refresh Model Projections (Python API)', 'refreshModelProjections')
    .addSeparator()
    .addItem('Setup / Reset Workbook', 'setupSpreadsheet')
    .addToUi();
}

function refreshAll() {
  refreshSchedule();
  seedWatchlist();
  refreshPlayerStats();
  refreshDKOdds();
  refreshFDOdds();
  SpreadsheetApp.getActive().toast('Refresh complete', 'MLB Edge', 5);
}

/*************************************************************
 * SETUP — creates all tabs with headers. Safe to re-run.
 *************************************************************/
function setupSpreadsheet() {
  const ss = SpreadsheetApp.getActive();

  // Config
  let s = getOrCreate(ss, TAB.CONFIG);
  s.clear();
  s.getRange('A1:B1').setValues([['key','value']]).setFontWeight('bold');
  s.getRange('A2:B13').setValues([
    ['season', new Date().getFullYear()],
    ['date', Utilities.formatDate(new Date(), 'America/Chicago', 'yyyy-MM-dd')],
    ['timezone', 'America/Chicago'],
    ['edgeThreshold', 0.03],
    ['kellyCap', 0.25],
    ['last30Days', 30],
    ['lineupBoostTop4', 1.05],
    ['lineupBoostMid', 1.00],
    ['lineupBoostBottom', 0.92],
    ['parkFactorDefault', 1.00],
    ['starterAdjDefault', 1.00],
    ['overdispersion', 1.30],
  ]);
  s.setColumnWidths(1, 2, 180);

  // Watchlist
  s = getOrCreate(ss, TAB.WATCHLIST);
  s.clear();
  s.getRange('A1:F1')
    .setValues([['playerId','name','teamAbbr','gamePk','lineupSpot','include']])
    .setFontWeight('bold');
  s.getRange('F2:F500').insertCheckboxes();

  // Games_Today
  s = getOrCreate(ss, TAB.GAMES);
  s.clear();
  s.getRange('A1:K1').setValues([[
    'gamePk','startsAtLocal','awayAbbr','awayName','homeAbbr','homeName',
    'awaySpId','awaySpName','homeSpId','homeSpName','venue'
  ]]).setFontWeight('bold');

  // PlayerStats
  s = getOrCreate(ss, TAB.STATS);
  s.clear();
  s.getRange('A1:M1').setValues([[
    'playerId','name','team','G','PA','H','R','RBI','HRR',
    'rateSoFar','last30Mean','last30SD','gamesRemaining'
  ]]).setFontWeight('bold');

  // Odds
  s = getOrCreate(ss, TAB.ODDS);
  s.clear();
  s.getRange('A1:I1').setValues([[
    'source','scope','playerId','name','gameId','line','overOdds','underOdds','fetchedAt'
  ]]).setFontWeight('bold');
  const sourceRule = SpreadsheetApp.newDataValidation()
    .requireValueInList(['DK','FD','DK_Manual','FD_Manual','Other'], true).build();
  s.getRange('A2:A1000').setDataValidation(sourceRule);
  const scopeRule = SpreadsheetApp.newDataValidation()
    .requireValueInList(['game','season'], true).build();
  s.getRange('B2:B1000').setDataValidation(scopeRule);

  // PerGame_Edge
  s = getOrCreate(ss, TAB.PERGAME);
  s.clear();
  s.getRange('A1:S1').setValues([[
    'playerId','name','team','line','overOdds','underOdds',
    'bookImpOver','bookImpUnder','bookFairOver','bookFairUnder',
    'lambda','modelOver','modelUnder','edgeOver','edgeUnder',
    'ev100Over','ev100Under','kellyOver','kellyUnder'
  ]]).setFontWeight('bold');

  // Season_Edge
  s = getOrCreate(ss, TAB.SEASON);
  s.clear();
  s.getRange('A1:U1').setValues([[
    'playerId','name','line','overOdds','underOdds',
    'bookImpOver','bookImpUnder','bookFairOver','bookFairUnder',
    'hrrToDate','gamesPlayed','gamesRemaining','rateProj',
    'expected','sigma','modelOver','modelUnder',
    'edgeOver','edgeUnder','ev100Over','ev100Under'
  ]]).setFontWeight('bold');

  SpreadsheetApp.getActive().toast('Setup complete — add Named Functions next.', 'MLB Edge', 7);
}

function getOrCreate(ss, name) {
  return ss.getSheetByName(name) || ss.insertSheet(name);
}

/*************************************************************
 * CONFIG READER
 *************************************************************/
function getConfig() {
  const s = SpreadsheetApp.getActive().getSheetByName(TAB.CONFIG);
  const rows = s.getRange('A2:B20').getValues();
  const c = {};
  rows.forEach(([k,v]) => { if (k) c[k] = v; });
  return c;
}

/*************************************************************
 * MLB STATS API — SCHEDULE
 *************************************************************/
function refreshSchedule() {
  const c = getConfig();
  const date = c.date instanceof Date
    ? Utilities.formatDate(c.date, c.timezone || 'America/Chicago', 'yyyy-MM-dd')
    : String(c.date);

  const url = `${MLB_BASE}/schedule?sportId=1&date=${date}&hydrate=probablePitcher,lineups,team`;
  const json = fetchJson(url);
  if (!json) return;

  const rows = [];
  const games = (json.dates && json.dates[0] && json.dates[0].games) || [];
  for (const g of games) {
    rows.push([
      g.gamePk,
      Utilities.formatDate(new Date(g.gameDate), c.timezone || 'America/Chicago', 'yyyy-MM-dd HH:mm'),
      g.teams.away.team.abbreviation || '',
      g.teams.away.team.name,
      g.teams.home.team.abbreviation || '',
      g.teams.home.team.name,
      (g.teams.away.probablePitcher && g.teams.away.probablePitcher.id) || '',
      (g.teams.away.probablePitcher && g.teams.away.probablePitcher.fullName) || '',
      (g.teams.home.probablePitcher && g.teams.home.probablePitcher.id) || '',
      (g.teams.home.probablePitcher && g.teams.home.probablePitcher.fullName) || '',
      (g.venue && g.venue.name) || ''
    ]);
  }

  const s = SpreadsheetApp.getActive().getSheetByName(TAB.GAMES);
  const last = s.getLastRow();
  if (last > 1) s.getRange(2,1,last-1,11).clearContent();
  if (rows.length) s.getRange(2,1,rows.length,11).setValues(rows);
}

/*************************************************************
 * SEED WATCHLIST from today's probable lineups
 * (Probables aren't always posted; for unposted games we fall
 *  back to posted starting 9 from recent games.)
 *************************************************************/
function seedWatchlist() {
  const c = getConfig();
  const date = c.date instanceof Date
    ? Utilities.formatDate(c.date, c.timezone || 'America/Chicago', 'yyyy-MM-dd')
    : String(c.date);

  const url = `${MLB_BASE}/schedule?sportId=1&date=${date}&hydrate=lineups,team`;
  const json = fetchJson(url);
  if (!json) return;

  const rows = [];
  const games = (json.dates && json.dates[0] && json.dates[0].games) || [];
  for (const g of games) {
    const gamePk = g.gamePk;
    for (const side of ['home','away']) {
      const teamAbbr = g.teams[side].team.abbreviation || '';
      const lineup = (g.lineups && (g.lineups[`${side}Players`] || g.lineups[`${side}Batters`])) || [];
      for (let i = 0; i < lineup.length; i++) {
        const p = lineup[i];
        rows.push([p.id, p.fullName, teamAbbr, gamePk, i+1, true]);
      }
    }
  }

  const s = SpreadsheetApp.getActive().getSheetByName(TAB.WATCHLIST);
  const last = s.getLastRow();
  if (last > 1) s.getRange(2,1,last-1,6).clearContent();
  if (rows.length) {
    s.getRange(2,1,rows.length,5).setValues(rows.map(r => r.slice(0,5)));
    s.getRange(2,6,rows.length,1).insertCheckboxes();
    s.getRange(2,6,rows.length,1).setValues(rows.map(r => [r[5]]));
  }

  if (!rows.length) {
    SpreadsheetApp.getActive().toast('No lineups posted yet. Add playerIds manually or re-run later.', 'MLB Edge', 7);
  }
}

/*************************************************************
 * PLAYER STATS — season totals + last-N game log
 *************************************************************/
function refreshPlayerStats() {
  const c = getConfig();
  const season = c.season || new Date().getFullYear();
  const last30Days = c.last30Days || 30;

  const ws = SpreadsheetApp.getActive().getSheetByName(TAB.WATCHLIST);
  const last = ws.getLastRow();
  if (last < 2) return;
  const watchlist = ws.getRange(2,1,last-1,6).getValues()
    .filter(r => r[0] && r[5] === true);

  const rows = [];
  for (const [playerId, name, teamAbbr] of watchlist) {
    // Season totals
    const sUrl = `${MLB_BASE}/people/${playerId}/stats?stats=season&season=${season}&group=hitting`;
    const sJson = fetchJson(sUrl);
    const stat = (sJson && sJson.stats && sJson.stats[0] && sJson.stats[0].splits && sJson.stats[0].splits[0] && sJson.stats[0].splits[0].stat) || {};
    const G = Number(stat.gamesPlayed || 0);
    const PA = Number(stat.plateAppearances || 0);
    const H = Number(stat.hits || 0);
    const R = Number(stat.runs || 0);
    const RBI = Number(stat.rbi || 0);
    const HRR = H + R + RBI;

    // Game log
    const gUrl = `${MLB_BASE}/people/${playerId}/stats?stats=gameLog&season=${season}&group=hitting`;
    const gJson = fetchJson(gUrl);
    const splits = (gJson && gJson.stats && gJson.stats[0] && gJson.stats[0].splits) || [];
    const recent = splits.slice(-last30Days);
    const perGame = recent.map(sp => {
      const st = sp.stat || {};
      return Number(st.hits||0) + Number(st.runs||0) + Number(st.rbi||0);
    });
    const mean30 = perGame.length ? perGame.reduce((a,b)=>a+b,0) / perGame.length : 0;
    const sd30 = perGame.length > 1 ? stdev(perGame) : 0;

    rows.push([playerId, name, teamAbbr, G, PA, H, R, RBI, HRR, null, mean30, sd30, null]);
    Utilities.sleep(100); // polite rate limit
  }

  const s = SpreadsheetApp.getActive().getSheetByName(TAB.STATS);
  const lastR = s.getLastRow();
  if (lastR > 1) s.getRange(2,1,lastR-1,13).clearContent();
  if (rows.length) {
    s.getRange(2,1,rows.length,13).setValues(rows);
    // fill computed formulas for rateSoFar (J) and gamesRemaining (M)
    for (let i = 0; i < rows.length; i++) {
      const r = i + 2;
      s.getRange(r, 10).setFormula(`=IFERROR(I${r}/D${r}, 0)`);
      s.getRange(r, 13).setFormula(`=MAX(0, 162-D${r})`);
    }
  }
}

function stdev(arr) {
  const m = arr.reduce((a,b)=>a+b,0) / arr.length;
  const v = arr.reduce((a,b)=>a+(b-m)*(b-m),0) / (arr.length-1);
  return Math.sqrt(v);
}

/*************************************************************
 * DK SCRAPER — best effort.
 * DK's structure: eventgroup → offerCategories → subcategories.
 * We search for a category/subcategory whose name matches
 * hits+runs+rbi. This may return 0 rows on any given day.
 *************************************************************/
function refreshDKOdds() {
  const url = `https://sportsbook.draftkings.com/sites/US-SB/api/v5/eventgroups/${DK_EVENTGROUP_MLB}?format=json`;
  const json = fetchJson(url, { 'User-Agent': UA, 'Accept': 'application/json' });
  if (!json || !json.eventGroup) {
    SpreadsheetApp.getActive().toast('DK: fetch failed or unexpected shape', 'MLB Edge', 5);
    return;
  }

  const cats = json.eventGroup.offerCategories || [];
  const rows = [];
  for (const cat of cats) {
    const subs = cat.offerSubcategoryDescriptors || [];
    for (const sub of subs) {
      if (!/hits.*runs.*rb/i.test(sub.name || '')) continue;
      const subUrl = `https://sportsbook.draftkings.com/sites/US-SB/api/v5/eventgroups/${DK_EVENTGROUP_MLB}/categories/${cat.categoryId}/subcategories/${sub.subcategoryId}?format=json`;
      const subJson = fetchJson(subUrl, { 'User-Agent': UA, 'Accept': 'application/json' });
      const subSub = subJson && subJson.eventGroup && subJson.eventGroup.offerCategories;
      if (!subSub) continue;
      for (const c2 of subSub) {
        for (const s2 of (c2.offerSubcategoryDescriptors || [])) {
          const blocks = (s2.offerSubcategory && s2.offerSubcategory.offers) || [];
          for (const eventOffers of blocks) {
            for (const offer of eventOffers) {
              if (!/hits.*runs.*rbi/i.test(offer.label || '')) continue;
              const eventId = offer.eventId;
              const outcomes = offer.outcomes || [];
              const over = outcomes.find(o => /over/i.test(o.label));
              const under = outcomes.find(o => /under/i.test(o.label));
              if (!over || !under) continue;
              const playerName = offer.playerNameIdentifier || offer.participant || '';
              rows.push([
                'DK', 'game', '', playerName, eventId,
                Number(over.line), Number(over.oddsAmerican), Number(under.oddsAmerican),
                new Date()
              ]);
            }
          }
        }
      }
    }
  }

  writeScrapedOdds('DK', rows);
  SpreadsheetApp.getActive().toast(`DK: wrote ${rows.length} offers`, 'MLB Edge', 5);
}

/*************************************************************
 * FD SCRAPER — best effort.
 *************************************************************/
function refreshFDOdds() {
  const url = `${FD_BASE}/api/content-managed-page?page=CUSTOM&customPageId=mlb&pbHorizontal=false&_ak=${FD_AK}&timezone=America%2FNew_York`;
  const json = fetchJson(url, { 'User-Agent': UA, 'Accept': 'application/json' });
  if (!json) {
    SpreadsheetApp.getActive().toast('FD: fetch failed', 'MLB Edge', 5);
    return;
  }

  // Collect event IDs from the content-managed page
  const events = (json.attachments && json.attachments.events) || {};
  const eventIds = Object.keys(events);
  const rows = [];

  for (const eid of eventIds) {
    const eUrl = `${FD_BASE}/api/event-page?eventId=${eid}&_ak=${FD_AK}`;
    const ej = fetchJson(eUrl, { 'User-Agent': UA, 'Accept': 'application/json' });
    if (!ej) continue;
    const markets = (ej.attachments && ej.attachments.markets) || {};
    for (const mid of Object.keys(markets)) {
      const m = markets[mid];
      if (!/hits.*runs.*rbi/i.test(m.marketName || '')) continue;
      const sels = m.runners || [];
      // FD often pairs Over/Under as two runners on the same market with handicap
      const line = m.handicap !== undefined ? Number(m.handicap) : (sels[0] && sels[0].handicap);
      const over = sels.find(r => /over/i.test(r.runnerName));
      const under = sels.find(r => /under/i.test(r.runnerName));
      if (!over || !under) continue;
      const playerName = (m.marketName || '').replace(/hits.*runs.*rbi/i,'').trim();
      rows.push([
        'FD', 'game', '', playerName, eid,
        Number(line),
        Number(over.winRunnerOdds && over.winRunnerOdds.americanDisplayOdds && over.winRunnerOdds.americanDisplayOdds.americanOdds),
        Number(under.winRunnerOdds && under.winRunnerOdds.americanDisplayOdds && under.winRunnerOdds.americanDisplayOdds.americanOdds),
        new Date()
      ]);
    }
    Utilities.sleep(120);
  }

  writeScrapedOdds('FD', rows);
  SpreadsheetApp.getActive().toast(`FD: wrote ${rows.length} offers`, 'MLB Edge', 5);
}

function writeScrapedOdds(source, rows) {
  const s = SpreadsheetApp.getActive().getSheetByName(TAB.ODDS);
  const data = s.getDataRange().getValues();
  // Remove existing rows with this source
  const kept = [data[0]]; // header
  for (let i = 1; i < data.length; i++) {
    if (data[i][0] !== source) kept.push(data[i]);
  }
  // Clear and rewrite
  s.clear();
  s.getRange(1,1,1,9).setValues([['source','scope','playerId','name','gameId','line','overOdds','underOdds','fetchedAt']]).setFontWeight('bold');
  const combined = kept.slice(1).concat(rows);
  if (combined.length) {
    s.getRange(2,1,combined.length,9).setValues(combined);
  }
  // Reapply validation
  const sourceRule = SpreadsheetApp.newDataValidation()
    .requireValueInList(['DK','FD','DK_Manual','FD_Manual','Other'], true).build();
  s.getRange('A2:A1000').setDataValidation(sourceRule);
  const scopeRule = SpreadsheetApp.newDataValidation()
    .requireValueInList(['game','season'], true).build();
  s.getRange('B2:B1000').setDataValidation(scopeRule);
}

function clearScrapedOdds() {
  const s = SpreadsheetApp.getActive().getSheetByName(TAB.ODDS);
  const data = s.getDataRange().getValues();
  const kept = [data[0]];
  for (let i = 1; i < data.length; i++) {
    const src = data[i][0];
    if (src === 'DK_Manual' || src === 'FD_Manual' || src === 'Other') kept.push(data[i]);
  }
  s.clear();
  s.getRange(1,1,kept.length,9).setValues(kept);
  s.getRange(1,1,1,9).setFontWeight('bold');
}

/*************************************************************
 * HTTP helper
 *************************************************************/
function fetchJson(url, headers) {
  try {
    const res = UrlFetchApp.fetch(url, {
      muteHttpExceptions: true,
      headers: headers || { 'Accept': 'application/json', 'User-Agent': UA },
      followRedirects: true,
    });
    const code = res.getResponseCode();
    if (code !== 200) {
      console.warn(`HTTP ${code} for ${url}`);
      return null;
    }
    return JSON.parse(res.getContentText());
  } catch (e) {
    console.warn(`Fetch error for ${url}: ${e}`);
    return null;
  }
}
