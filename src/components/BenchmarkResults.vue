<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowDown, ArrowUp, ArrowUpRight, ChevronsUpDown } from 'lucide-vue-next'
import {
  correlations,
  lowerIsBetter,
  metricGroups,
  results,
  tasks,
  type Metric,
  type Task,
} from '../data/results'

const paper = 'https://arxiv.org/html/2512.23994v5'
const task = ref<Task>('T2AV')
const metric = ref<Metric>('CPRS')
const ascending = ref(false)
const table = ref<HTMLElement>()
const models = computed(() => results.filter((row) => row.task === task.value))
const columns = computed(() =>
  metricGroups.flatMap(({ keys }) =>
    keys.map((key) => {
      const scores = models.value.map((row) => row.scores[key]).filter((n) => n !== null)
      const max = scores.length ? Math.max(...scores) : null
      return {
        key,
        max,
        best: max !== null && lowerIsBetter.has(key) ? Math.min(...scores) : max,
        decimals: key === 'FVD' || key === 'KVD' || key === 'FAD' ? 2 : 4,
      }
    }),
  ),
)

function sortBy(key: Metric) {
  ascending.value = key === metric.value ? !ascending.value : lowerIsBetter.has(key)
  metric.value = key
}

function selectTask(next: Task) {
  task.value = next
  if (!columns.value.some((col) => col.key === metric.value && col.max !== null)) {
    sortBy('CPRS')
    table.value?.scrollTo({ left: 0 })
  }
}

const sorted = computed(() =>
  [...models.value].sort((a, b) => {
    const x = a.scores[metric.value]
    const y = b.scores[metric.value]
    if (x === null || y === null) return Number(x === null) - Number(y === null)
    return ascending.value ? x - y : y - x
  }),
)

const correlationAscending = ref(false)
const humanScores = computed(() =>
  [...correlations].sort((a, b) => (correlationAscending.value ? a.r - b.r : b.r - a.r)),
)
</script>

<template>
  <section id="results" aria-labelledby="results-title">
    <div class="spread">
      <h2 id="results-title">Results</h2>
      <a :href="paper + '#S4.T2'" target="_blank" rel="noopener">
        Table 2 <ArrowUpRight :size="16" />
      </a>
    </div>
    <div class="spread controls">
      <div role="group" aria-label="Generation task" class="tasks">
        <button
          v-for="(label, key) in tasks"
          :key="key"
          :title="label"
          :aria-pressed="task === key"
          @click="selectTask(key)"
        >
          {{ key }}
        </button>
      </div>
      <p>Click a metric to sort best first. Click again to reverse.</p>
    </div>
    <div ref="table" class="scores" role="region" :aria-label="tasks[task]" tabindex="0">
      <table :aria-label="tasks[task] + ' model scores'">
        <thead>
          <tr>
            <th rowspan="2" scope="col" class="model">Model</th>
            <th v-for="group in metricGroups" :key="group.label" :colspan="group.keys.length">
              {{ group.label }}
            </th>
          </tr>
          <tr>
            <th
              v-for="col in columns"
              :key="col.key"
              scope="col"
              :aria-sort="metric === col.key ? (ascending ? 'ascending' : 'descending') : undefined"
            >
              <button
                :disabled="col.max === null"
                :title="col.max === null ? 'Not applicable' : lowerIsBetter.has(col.key) ? 'Lower is better' : 'Higher is better'"
                @click="sortBy(col.key)"
              >
                {{ col.key }}
                <template v-if="col.max !== null">
                  <ChevronsUpDown v-if="metric !== col.key" :size="13" />
                  <ArrowUp v-else-if="ascending" :size="14" />
                  <ArrowDown v-else :size="14" />
                </template>
              </button>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in sorted" :key="row.model">
            <th class="model" scope="row">
              {{ row.model }}
              <small v-if="task === 'T2AV'">{{ row.commercial ? 'Commercial' : 'Open-source' }}</small>
            </th>
            <td
              v-for="col in columns"
              :key="col.key"
              :class="{ active: metric === col.key, best: col.best !== null && row.scores[col.key] === col.best }"
            >
              {{ row.scores[col.key]?.toFixed(col.decimals) ?? '—' }}
              <span v-if="metric === col.key && col.max" class="track" aria-hidden="true">
                <i :style="{ width: ((row.scores[col.key] ?? 0) / col.max) * 100 + '%' }" />
              </span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="notes">
      <p aria-live="polite">
        <strong>{{ metric }}</strong> · {{ lowerIsBetter.has(metric) ? 'Lower' : 'Higher' }} is better.
        Bars show values relative to the column maximum. Bold marks the best score in each column.
      </p>
      <p v-if="task === 'T2AV'">
        Commercial models were tested on 100 randomly sampled prompt pairs and open-source models on all 337.
      </p>
      <p v-else-if="task === 'V2A'">
        FVD and KVD do not apply. TV-IB and CLIP measure the supplied reference videos.
      </p>
      <p v-else>Each model received the first frame of the reference video.</p>
    </div>

    <div class="human">
      <div>
        <h3>Agreement with human ratings</h3>
        <p>
          Across T2AV models, CPRS has the strongest correlation with human ratings of how accurately
          sounds change in response to physical changes (PVR-MOS).
        </p>
        <p>FAD and DeSync are negated so that higher scores indicate better performance.</p>
        <a :href="paper + '#S4.T3'" target="_blank" rel="noopener">
          Table 3 <ArrowUpRight :size="16" />
        </a>
      </div>
      <table aria-label="Correlation with mean PVR-MOS">
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col" :aria-sort="correlationAscending ? 'ascending' : 'descending'">
              <button @click="correlationAscending = !correlationAscending">
                Pearson r
                <ArrowUp v-if="correlationAscending" :size="15" /><ArrowDown v-else :size="15" />
              </button>
            </th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="{ metric: name, r } in humanScores" :key="name" :class="{ best: name === 'CPRS' }">
            <th scope="row">{{ name }}</th>
            <td>
              <div>
                <span class="track" aria-hidden="true"><i :style="{ width: r * 100 + '%' }" /></span>
                {{ r.toFixed(2) }}
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>

<style scoped>
#results {
  grid-column: 1 / -1;
  min-width: 0;
  border-top: 1px solid var(--line);
  padding-top: 48px;
  margin-top: 20px;
  scroll-margin-top: -30px;
}
a, button {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 14px;
  font-weight: 560;
}
p {
  color: var(--muted);
  font-size: 14px;
}
.controls {
  margin: 24px 0 16px;
  flex-wrap: wrap;
}
.tasks {
  display: flex;
  padding: 4px;
  background: #ecebe5;
  border-radius: 11px;
}
.tasks button {
  padding: 9px 20px;
  border-radius: 8px;
}
.tasks button:hover {
  background: #fff;
}
.tasks [aria-pressed="true"], .tasks [aria-pressed="true"]:hover {
  background: var(--ink);
  color: white;
}
.scores {
  overflow-x: auto;
  border-radius: 14px;
  border: 1px solid var(--line);
  background: white;
}
table {
  width: 100%;
  border-spacing: 0;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
th {
  font-weight: 560;
  text-align: left;
}
.scores th:not(.model), .scores td {
  text-align: center;
}
.scores thead {
  background: #f5f4f0;
}
.scores thead tr:first-child th {
  padding-block: 10px;
  background: #edece7;
}
.scores thead tr:first-child th + th {
  border-left: 1px solid var(--line);
}
.model {
  position: sticky;
  left: 0;
  z-index: 1;
  white-space: nowrap;
  min-width: 165px;
  padding: 9px 16px;
  background: #fff;
  box-shadow: 1px 0 var(--line);
}
.model small {
  display: block;
  color: var(--muted);
  font-weight: 430;
  font-size: 11px;
}
th button {
  font-size: 13px;
  justify-content: center;
  padding: 0 10px;
  min-height: 44px;
  width: 100%;
  white-space: nowrap;
  outline-offset: -3px;
}
th button:disabled {
  color: var(--muted);
  cursor: default;
}
th:not([aria-sort]) svg {
  color: #777872;
}
th button:enabled:hover, .scores th[aria-sort] {
  color: #a82e09;
  background: #ffe3d4;
}
.scores tbody :is(th, td) {
  border-top: 1px solid #eae9e4;
}
.scores td {
  min-width: 76px;
  padding: 12px 10px;
}
.scores tr:hover :is(th, td) {
  background-color: #f8f7f3;
}
.scores .active {
  background: #fff4ed;
}
.best {
  color: #a82e09;
  font-weight: 720;
}
.track, .track i {
  display: block;
  border-radius: 5px;
  height: 100%;
  background: var(--accent);
}
.track {
  background: #e9e7e1;
  height: 4px;
  margin-top: 4px;
}
.notes {
  margin-top: 14px;
}
.notes p {
  font-size: 13px;
  line-height: 1.7;
}
.human {
  margin: 44px 0 12px;
  display: grid;
  grid-template-columns: 2fr 3fr;
  gap: 7%;
  border-block: 1px solid var(--line);
  padding-block: 36px;
}
.human p {
  margin: 16px 0;
  line-height: 1.65;
  font-size: 15px;
}
.human thead th {
  border-bottom: 1px solid var(--line);
}
.human tbody th {
  width: 85px;
  font-weight: inherit;
  padding-block: 6px;
}
.human th button {
  justify-content: end;
  padding: 0;
}
.human td div {
  display: flex;
  gap: 16px;
  align-items: center;
}
.human .track {
  flex: 1;
  height: 9px;
  margin: 0;
}
.human tr:not(.best) i {
  background: #898d87;
}
@media (min-width: 801px) and (max-width: 1320px) {
  .scores td {
    min-width: 67px;
    padding-inline: 6px;
  }
  .scores th button {
    padding-inline: 5px;
    gap: 2px;
  }
  .model {
    min-width: 144px;
    padding-inline: 10px;
  }
}
@media (max-width: 800px) {
  .human {
    grid-template-columns: 1fr;
    gap: 12px;
  }
  .model {
    min-width: 126px;
    max-width: 140px;
    padding-inline: 10px;
    white-space: normal;
    overflow-wrap: anywhere;
  }
  .tasks {
    width: 100%;
  }
  .tasks button {
    flex: 1;
    justify-content: center;
    padding-inline: 8px;
  }
}
</style>
