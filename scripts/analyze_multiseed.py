#!/usr/bin/env python3
"""Aggregate identically configured completed matrix summaries across seeds."""
import argparse
import json
import math
import pathlib
import statistics


parser = argparse.ArgumentParser()
parser.add_argument('--matrices', nargs='+', required=True, help='completed matrix directories')
parser.add_argument('--out', required=True)
args = parser.parse_args()

summaries = [json.loads((pathlib.Path(directory) / 'matrix-summary.json').read_text())
             for directory in args.matrices]
if len(summaries) < 2:
    raise SystemExit('at least two completed matrix summaries are required')
policies = ('fcfs', 'k-lpm', 'calibrated', 'dependency-aware')
metrics = ('latency_p50_seconds', 'latency_p95_seconds',
           'engine_admission_wait_p50_seconds', 'engine_admission_wait_p95_seconds',
           'completed_questions_per_minute', 'accuracy_over_scored_questions',
           'prefill_gpu_ms_p50', 'prefill_gpu_ms_p95',
           'predictor_candidate_coverage', 'baseline_fallback_admissions',
           'dependency_score_admissions', 'question_failures', 'request_failures',
           'fairness_cycle_errors')
rows = {policy: [] for policy in policies}
for summary in summaries:
    by_policy = {row['policy']: row for row in summary['policies']}
    if tuple(by_policy) != policies:
        raise SystemExit('matrix has missing or unexpected policy rows')
    for policy in policies:
        rows[policy].append(by_policy[policy])


def aggregate(values):
    values = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if len(values) != len(summaries):
        return None
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(values))
    return {'n': len(values), 'mean': mean, 'stddev': std,
            'ci95_low': mean - ci95, 'ci95_high': mean + ci95}


result = {
    'matrix_directories': [str(pathlib.Path(directory).resolve()) for directory in args.matrices],
    'trace_hashes': [summary['trace_sha256'] for summary in summaries],
    'seed_count': len(summaries),
    'policies': {policy: {metric: aggregate([row.get(metric) for row in rows[policy]])
                          for metric in metrics}
                 for policy in policies},
}
output = pathlib.Path(args.out)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2) + '\n')
print('Aggregated', len(summaries), 'matrix seeds at', output)
