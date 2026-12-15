<script setup lang="ts">
import {
  ArrowUpRight,
  Clapperboard,
  Database,
  FileText,
  Layers3,
  AudioLines,
  Network,
  Quote,
  Trophy,
  GitCompareArrows,
} from 'lucide-vue-next'
import MediaPlayer from './MediaPlayer.vue'

const base = import.meta.env.BASE_URL
const stats = [
  { icon: Clapperboard, value: '11,605', label: 'Real-world videos' },
  { icon: GitCompareArrows, value: '337', label: 'Prompt pairs' },
  { icon: Layers3, value: '6', label: 'Physical dimensions' },
  { icon: AudioLines, value: '41', label: 'Test points' },
  { icon: Network, value: '17', label: 'Models evaluated' },
]
</script>

<template>
  <section class="wrap" id="overview">
    <div class="hero">
      <div class="hero-info">
        <div class="award"><Trophy :size="17" /> ACM MM 2026 <span>/</span> Outstanding Paper Award</div>
        <h1>PhyAVBench<span>.</span></h1>
        <p class="subtitle">
          A Challenging Audio Physics-Sensitivity Benchmark for Physically Grounded Text-to-Audio-Video
          Generation
        </p>
        <div class="actions">
          <a class="btn primary" href="https://arxiv.org/abs/2512.23994" target="_blank" rel="noopener">
            <FileText /> Paper <ArrowUpRight class="arrow" />
          </a>
          <a
            class="btn"
            href="https://huggingface.co/datasets/imxtx/PhyAV-Sound-11K"
            target="_blank"
            rel="noopener"
          >
            <Database /> Dataset <ArrowUpRight class="arrow" />
          </a>
          <a class="btn" href="#citation"><Quote /> Cite</a>
        </div>
      </div>
      <MediaPlayer
        id="video"
        :src="base + 'videos/PhyAVBench-English.mp4'"
        :poster="base + 'images/overview.webp'"
        label="Watch overview"
        overview
      />
    </div>
    <div class="author-block">
      <ul class="author-list" aria-label="Authors">
        <li>Tianxin Xie<sup>1,2,†</sup></li>
        <li>Wentao Lei<sup>1,†</sup></li>
        <li>Kai Jiang<sup>1,†</sup></li>
        <li>Guanjie Huang<sup>1,†</sup></li>
        <li>Pengfei Zhang<sup>1,†</sup></li>
        <li>Chunhui Zhang<sup>1</sup></li>
        <li>Fengji Ma<sup>1</sup></li>
        <li>Haoyu He<sup>1</sup></li>
        <li>Han Zhang<sup>1</sup></li>
        <li>Jiangshan He<sup>1</sup></li>
        <li>Jinting Wang<sup>1</sup></li>
        <li>Linghan Fang<sup>1</sup></li>
        <li>Lufei Gao<sup>1</sup></li>
        <li>Orkesh Ablet<sup>1</sup></li>
        <li>Peihua Zhang<sup>2</sup></li>
        <li>Ruolin Hu<sup>1</sup></li>
        <li>Shengyu Li<sup>1</sup></li>
        <li>Weilin Lin<sup>1</sup></li>
        <li>Xiaoyang Feng<sup>1</sup></li>
        <li>Xinyue Yang<sup>1</sup></li>
        <li>Yan Rong<sup>1</sup></li>
        <li>Yanyun Wang<sup>1</sup></li>
        <li>Zihang Shao<sup>1</sup></li>
        <li>Zelin Zhao<sup>1</sup></li>
        <li>Chenxing Li<sup>2</sup></li>
        <li>Shan Yang<sup>2</sup></li>
        <li>Wenfu Wang<sup>2</sup></li>
        <li>Meng Yu<sup>2</sup></li>
        <li>Dong Yu<sup>2</sup></li>
        <li>Li Liu<sup>1,*</sup></li>
      </ul>
      <p class="affiliations">
        <span><sup>1</sup> HKUST(GZ)</span>
        <span><sup>2</sup> Tencent</span>
      </p>
      <p class="author-notes">
        <span><sup>†</sup> Core contributors</span>
        <span><sup>*</sup> Corresponding author: Li Liu</span>
      </p>
    </div>
    <dl class="stats">
      <div v-for="stat in stats" :key="stat.label">
        <dt><component :is="stat.icon" :size="22" />{{ stat.label }}</dt>
        <dd>{{ stat.value }}</dd>
      </div>
    </dl>
  </section>
</template>
