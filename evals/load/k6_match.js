// k6 load test for the job matcher with the LLM stubbed out (measures our own backend: embedding, retrieval, filtering, API).
// Start the API:  LLM_PROVIDER=stub JOBS_SOURCE=live uvicorn app.main:app --port 8000
// Run:            k6 run evals/load/k6_match.js
import http from 'k6/http';
import { check } from 'k6';

const MESSAGES = [
  'I want to build LLM agents in Python, remote is fine',
  'Backend engineer, FastAPI and PostgreSQL, no on-call please',
  'Frontend React TypeScript role, product minded',
  'Data engineer with Spark and Airflow experience',
  'Machine learning engineer, recommender systems and ranking',
];

export const options = {
  stages: [
    { duration: '30s', target: 5 },
    { duration: '30s', target: 10 },
    { duration: '30s', target: 20 },
    { duration: '15s', target: 0 },
  ],
  thresholds: { http_req_failed: ['rate<0.01'], http_req_duration: ['p(95)<1000'] },
};

export default function () {
  const msg = MESSAGES[Math.floor(Math.random() * MESSAGES.length)];
  const res = http.post(`${__ENV.API || 'http://127.0.0.1:8000'}/api/v1/jobs/match`,
    JSON.stringify({ message: msg, top_k: 5 }), { headers: { 'Content-Type': 'application/json' } });
  check(res, { 'status 200': (r) => r.status === 200, 'has matches': (r) => r.json('matches').length > 0 });
}
