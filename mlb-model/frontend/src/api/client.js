import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:5001';

const client = axios.create({
  baseURL: API_BASE,
  timeout: 10000,
});

export const api = {
  // Games
  getGamesToday:    ()           => client.get('/api/games/today'),
  getGamesByDate:   (date)       => client.get(`/api/games/${date}`),
  getGameDetail:    (gameId)     => client.get(`/api/game/${gameId}`),

  // Bets
  logBet:           (data)       => client.post('/api/bets', data),
  settleBet:        (betId, data)=> client.put(`/api/bets/${betId}/settle`, data),
  getBets:          (params)     => client.get('/api/bets', { params }),

  // Stats
  getSummary:       ()           => client.get('/api/stats/summary'),
  getStatsByType:   ()           => client.get('/api/stats/by-type'),
  getStatsByMonth:  ()           => client.get('/api/stats/by-month'),
  getCLV:           ()           => client.get('/api/stats/clv'),

  // Model
  getFeatureImportance: ()       => client.get('/api/model/features'),

  // Health
  health:           ()           => client.get('/api/health'),
};

export default client;
