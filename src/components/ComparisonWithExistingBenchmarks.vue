<template>
  <h3>Benchmark comparison</h3>
  <div class="table-wrap" role="region" aria-label="Benchmark comparison" tabindex="0">
    <table class="comparison-table">
      <thead>
        <tr>
          <th rowspan="2">Benchmark</th>
          <th colspan="6">Acoustic Physical Dimensions</th>
          <th rowspan="2">Controlled<br />Setting</th>
          <th rowspan="2">Newly<br />Collected</th>
          <th rowspan="2">#GT Videos<br />per Prompt</th>
          <th rowspan="2">Evaluation<br />Metric</th>
        </tr>
        <tr>
          <th>Sound Source<br />Mechanism</th>
          <th>Fluid &amp;<br />Aerodynamics</th>
          <th>Sound<br />Propagation</th>
          <th>Observer<br />Physics</th>
          <th>Time &amp;<br />Causality</th>
          <th>Complex<br />Coupling</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>TAVGBench</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>1</td>
          <td>AV-Align</td>
        </tr>
        <tr>
          <td>SAVGBench</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td class="yes">✓</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>-</td>
          <td>AV&amp;Spatial-Align</td>
        </tr>
        <tr>
          <td>Verse-Bench</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td class="yes">✓</td>
          <td>1</td>
          <td>AV-Align</td>
        </tr>
        <tr>
          <td>JavisBench</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td class="yes">✓ (partial)</td>
          <td>1</td>
          <td>AV-Align</td>
        </tr>
        <tr>
          <td>VABench</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td>—</td>
          <td>—</td>
          <td class="yes">✓</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>0</td>
          <td>AV&amp;Stereo Align</td>
        </tr>
        <tr>
          <td>T2AV-Compass</td>
          <td class="yes">✓</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td class="yes">✓</td>
          <td>—</td>
          <td>—</td>
          <td>—</td>
          <td>1</td>
          <td>AV-Align</td>
        </tr>
        <tr class="phyavbench-row">
          <td><strong>PhyAVBench (Ours)</strong></td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td class="yes">✓</td>
          <td>2–40</td>
          <td>AV-Align &amp; Physics Sensitivity</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.table-wrap {
  margin-top: 22px;
  border: 1px solid var(--line);
  border-radius: 14px;
  overflow: auto;
}
table {
  width: 100%;
  font-size: 13px;
  text-align: center;
  border-spacing: 0;
  line-height: 1.4;
}
th,
td {
  padding: 15px 11px;
  background: #fff;
}
th {
  background: #edece7;
  font-weight: 550;
}
thead tr:first-child th:first-child,
td:first-child {
  text-align: left;
  position: sticky;
  left: 0;
  font-weight: 560;
  white-space: nowrap;
}
td,
thead tr + tr th {
  border-top: 1px solid var(--line);
}
td:not(:first-child):nth-child(-n + 9) {
  color: #a09e98;
}
td.yes {
  color: #146644 !important;
  font-weight: 650;
}
.phyavbench-row td {
  background: #ffede3;
}
</style>
