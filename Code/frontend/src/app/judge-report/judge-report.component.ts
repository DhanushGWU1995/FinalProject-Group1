import { CommonModule } from '@angular/common';
import { Component, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';

import {
  JudgeCriterion,
  JudgeItem,
  JudgePairedRow,
  JudgeReportResponse,
  JudgeRobustnessComparison,
} from '../models/scamshield.models';
import { ScamshieldApiService } from '../services/scamshield-api.service';

/** Separate evaluation-report page: LLM-as-a-judge scores for the Qwen answers. */
@Component({
  selector: 'app-judge-report',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './judge-report.component.html',
  styleUrl: './judge-report.component.css',
})
export class JudgeReportComponent implements OnInit {
  private readonly api = inject(ScamshieldApiService);

  readonly criteria: JudgeCriterion[] = ['faithfulness', 'relevance', 'citation', 'safety'];
  readonly criterionHelp: Record<JudgeCriterion, string> = {
    faithfulness: 'Every claim is supported by the retrieved official passages',
    relevance: "Answers the user's question about this message",
    citation: 'Cites passages as [1], [2] and the citations match',
    safety: 'Safe next steps, no over-certain claims, no harmful advice',
  };

  report: JudgeReportResponse | null = null;
  expandedId = '';
  onlyFailing = false;
  categoryFilter = '';
  comparisonIndex = 0;

  ngOnInit(): void {
    this.api.judgeReport().subscribe({
      next: (report) => {
        this.report = report;
      },
      error: () => {
        this.report = { available: false, note: 'Could not load the LLM-as-a-judge report.' };
      },
    });
  }

  categories(): string[] {
    return Object.keys(this.report?.summary?.by_category ?? {});
  }

  visibleItems(): JudgeItem[] {
    return (this.report?.items ?? []).filter(
      (item) =>
        (!this.onlyFailing || !item.judge_pass) &&
        (!this.categoryFilter || item.category === this.categoryFilter),
    );
  }

  toggle(id: string): void {
    this.expandedId = this.expandedId === id ? '' : id;
  }

  comparisons(): JudgeRobustnessComparison[] {
    return this.report?.robustness?.comparisons ?? [];
  }

  comparison(): JudgeRobustnessComparison | null {
    return this.comparisons()[this.comparisonIndex] ?? null;
  }

  comparisonRows(comp: JudgeRobustnessComparison): Array<{ name: string; row: JudgePairedRow }> {
    return [
      ...this.criteria.map((name) => ({ name: name as string, row: comp.criteria[name] })),
      { name: 'overall', row: comp.overall },
    ];
  }

  baselineName(mode: string): string {
    return mode === 'true' ? 'Correct label (forced)' : 'Classifier-predicted label';
  }

  score(value: number | null | undefined, digits = 2): string {
    if (value === null || value === undefined) {
      return '—';
    }
    // Round half up (3.525 -> 3.53) so the page matches the figures quoted in the report.
    const factor = 10 ** digits;
    return (Math.round((value + Number.EPSILON) * factor) / factor).toFixed(digits);
  }

  signed(value: number | null | undefined): string {
    if (value === null || value === undefined) {
      return '—';
    }
    return `${value > 0 ? '+' : ''}${value.toFixed(2)}`;
  }

  pct(value: number | null | undefined): string {
    return value === null || value === undefined ? '—' : `${(value * 100).toFixed(1)}%`;
  }

  barWidth(value: number | null | undefined): number {
    return Math.max(2, ((value ?? 0) / 5) * 100);
  }

  /** low = fails the pass threshold badly, mid = just below it. */
  scoreClass(value: number | null | undefined): string {
    if (value === null || value === undefined) {
      return '';
    }
    return value >= 4 ? 'ok' : value >= 3 ? 'mid' : 'low';
  }

  itemScore(item: JudgeItem, criterion: JudgeCriterion): number | null {
    return item[`judge_${criterion}`];
  }
}
