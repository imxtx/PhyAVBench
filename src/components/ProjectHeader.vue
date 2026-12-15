<script setup lang="ts">
import { ref } from 'vue'
import {
  ArrowUpRight,
  ChevronDown,
  Clapperboard,
  Database,
  FileText,
  Layers3,
  AudioLines,
  Network,
  Quote,
  Trophy,
  X,
  GitCompareArrows,
} from 'lucide-vue-next'
import MediaPlayer from './MediaPlayer.vue'

const base = import.meta.env.BASE_URL
const authors = ref<HTMLDialogElement>()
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
        <div class="byline">
          <span>Tianxin Xie, Wentao Lei, Kai Jiang et al.</span>
          <button @click="authors?.showModal()">All 30 authors <ChevronDown :size="14" /></button>
        </div>
        <p class="institutes">HKUST(GZ) <span>·</span> Tencent</p>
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
    <dl class="stats">
      <div v-for="stat in stats" :key="stat.label">
        <dt><component :is="stat.icon" :size="22" />{{ stat.label }}</dt>
        <dd>{{ stat.value }}</dd>
      </div>
    </dl>
    <dialog ref="authors" aria-labelledby="authors-label" @click.self="authors?.close()">
      <div class="author-panel">
        <div class="spread">
          <h2 id="authors-label">Authors</h2>
          <button class="icon" aria-label="Close authors" @click="authors?.close()"><X /></button>
        </div>
        <div class="author-block">
          <p class="author-list">
            Tianxin Xie<sup>1,2,†</sup>, Wentao Lei<sup>1,†</sup>, Kai Jiang<sup>1,†</sup>, Guanjie
            Huang<sup>1,†</sup>, Pengfei Zhang<sup>1,†</sup>, Chunhui Zhang<sup>1</sup>, Fengji
            Ma<sup>1</sup>, Haoyu He<sup>1</sup>, Han Zhang<sup>1</sup>, Jiangshan He<sup>1</sup>,
            Jinting Wang<sup>1</sup>, Linghan Fang<sup>1</sup>, Lufei Gao<sup>1</sup>, Orkesh
            Ablet<sup>1</sup>, Peihua Zhang<sup>2</sup>, Ruolin Hu<sup>1</sup>, Shengyu Li<sup>1</sup>,
            Weilin Lin<sup>1</sup>, Xiaoyang Feng<sup>1</sup>, Xinyue Yang<sup>1</sup>, Yan
            Rong<sup>1</sup>, Yanyun Wang<sup>1</sup>, Zihang Shao<sup>1</sup>, Zelin Zhao<sup>1</sup>,
            Chenxing Li<sup>2</sup>, Shan Yang<sup>2</sup>, Wenfu Wang<sup>2</sup>, Meng Yu<sup>2</sup>,
            Dong Yu<sup>2</sup>, Li Liu<sup>1,*</sup>
          </p>
          <p class="affiliations"><sup>1</sup>HKUST(GZ) &nbsp;&nbsp; <sup>2</sup>Tencent</p>
          <p class="author-notes">
            <span><sup>†</sup> Core contributors.</span>
            <span><sup>*</sup> Corresponding author: Li Liu</span>
          </p>
        </div>
      </div>
    </dialog>
  </section>
</template>
