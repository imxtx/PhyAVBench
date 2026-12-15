<script setup lang="ts">
import { ref } from 'vue'
import { ArrowUpRight, Check, Copy, Expand, X } from 'lucide-vue-next'
import ComparisonWithExistingBenchmarks from './ComparisonWithExistingBenchmarks.vue'

const citation = `@inproceedings{xie2026phyavbench,
  author = {Xie, Tianxin and Lei, Wentao and Jiang, Kai and Huang, Guanjie and Zhang, Pengfei and Zhang, Chunhui and Ma, Fengji and He, Haoyu and Zhang, Han and He, Jiangshan and Wang, Jinting and Fang, Linghan and Gao, Lufei and Ablet, Orkesh and Zhang, Peihua and Hu, Ruolin and Li, Shengyu and Lin, Weilin and Feng, Xiaoyang and Yang, Xinyue and Rong, Yan and Wang, Yanyun and Shao, Zihang and Zhao, Zelin and Li, Chenxing and Yang, Shan and Wang, Wenfu and Yu, Meng and Yu, Dong and Liu, Li},
  title = {PhyAVBench: A Challenging Audio Physics-Sensitivity Benchmark for Physically Grounded Text-to-Audio-Video Generation},
  year = {2026},
  isbn = {9798400722134},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3767308.3836107},
  doi = {10.1145/3767308.3836107},
  abstract = {Text-to-audio-video (T2AV) generation is central to applications such as filmmaking and world modeling. However, current models often fail to produce physically plausible sounds. Previous benchmarks in this area primarily focus on audio-video temporal synchronization, while largely overlooking explicit evaluation of audio-physics grounding, thereby limiting the study of physically plausible audio-visual generation. To address this issue, we present PhyAVBench, the first benchmark designed to systematically evaluate the audio-physics grounding capabilities of T2AV, image-to-audio-video (I2AV), and video-to-audio (V2A) models. PhyAVBench offers PhyAV-Sound-11K, a new dataset of 25.5 hours of 11,605 audible videos collected from 184 participants to ensure diversity and avoid data leakage. It contains 337 paired-prompt groups with controlled physical variations that drive sound differences, each grounded with an average of 17 videos and spanning 6 audio-physics dimensions and 41 fine-grained test points, from basic phenomena (e.g., collision) to complex effects (e.g., Helmholtz resonance). Each video includes step-by-step audio-physics reasoning, and each prompt pair is annotated with the physical factors underlying their acoustic differences. Importantly, unlike prior benchmarks that cannot measure sensitivity to underlying acoustic conditions, PhyAVBench leverages paired text prompts to evaluate this capability. We term this evaluation paradigm the Audio-Physics Sensitivity Test (APST) and introduce a novel metric, the Contrastive Physical Response Score (CPRS), which quantifies the acoustic consistency between generated videos and their real-world counterparts. We conduct a comprehensive evaluation of 17 state-of-the-art (SOTA) models across T2AV, I2AV, and V2A tasks, along with human studies involving 74 participants, which show a strong positive correlation with the CPRS metric. Our results reveal that even leading commercial models struggle with fundamental audio-physical phenomena, exposing a critical gap beyond audio-visual synchronization and pointing to future research directions. We hope PhyAVBench will serve as a foundation for advancing physically grounded audio-visual generation. Code and datasets are available at https://github.com/imxtx/PhyAVBench.},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  pages = {12136–12145},
  numpages = {10},
  keywords = {audio-video generation, benchmark, physics-sensitivity, physical},
  location = {Rio de Janeiro, Brazil},
  series = {MM '26}
}`
const copied = ref(false)
const manualCopy = ref(false)
async function copyCitation() {
  try {
    await navigator.clipboard.writeText(citation)
    copied.value = true
    setTimeout(() => (copied.value = false), 2500)
  } catch {
    manualCopy.value = true
  }
}

const figures = [
  {
    image: 'apst',
    title: 'Audio-Physics Sensitivity Test',
    width: 1676,
    height: 872,
    caption:
      'Each pair of prompts changes one physical variable. The test compares how the sound changes in generated videos and real recordings.',
  },
  {
    image: 'pipeline',
    title: 'Data curation pipeline',
    width: 1814,
    height: 810,
    caption:
      '184 participants recorded 11,605 videos for PhyAV-Sound-11K. Each prompt group has 17 reference recordings on average.',
  },
  {
    image: 'radar',
    title: 'Model performance',
    width: 2972,
    height: 1132,
    caption:
      'The Contrastive Physical Response Score (CPRS) measures how closely generated audio follows the changes in real recordings across six physical dimensions.',
  },
]
const base = import.meta.env.BASE_URL
const viewer = ref<HTMLDialogElement>()
const selected = ref<(typeof figures)[number]>()
function enlarge(item: (typeof figures)[number]) {
  selected.value = item
  viewer.value?.showModal()
}
</script>

<template>
  <section id="method" class="wrap block">
    <h2>Method</h2>
    <p class="lead">
      Does a video model make a trickle sound different from a steady stream? We test whether changing
      one physical condition in a prompt produces the expected change in sound.
    </p>
    <details>
      <summary>Read the abstract</summary>
      <p>
        Text-to-audio-video (T2AV) generation is central to applications such as filmmaking and world
        modeling. However, current models often fail to produce physically plausible sounds. Previous
        benchmarks in this area primarily focus on audio-video temporal synchronization, while largely
        overlooking explicit evaluation of audio-physics grounding, thereby limiting the study of
        physically plausible audio-visual generation. To address this issue, we present
        <strong>PhyAVBench</strong>, the first benchmark designed to systematically evaluate the
        audio-physics grounding capabilities of T2AV, image-to-audio-video (I2AV), and video-to-audio
        (V2A) models. PhyAVBench offers <strong>PhyAV-Sound-11K</strong>, a new dataset of 25.5 hours of
        11,605 audible videos collected from 184 participants to ensure diversity and avoid data leakage.
        It contains 337 paired-prompt groups with controlled physical variations that drive sound
        differences, each grounded with an average of 17 videos and spanning 6 audio-physics dimensions
        and 41 fine-grained test points, from basic phenomena (e.g., collision) to complex effects (e.g.,
        Helmholtz resonance). Each video includes step-by-step audio-physics reasoning, and each prompt
        pair is annotated with the physical factors underlying their acoustic differences. Importantly,
        unlike prior benchmarks that cannot measure sensitivity to underlying acoustic conditions,
        PhyAVBench leverages paired text prompts to evaluate this capability. We term this evaluation
        paradigm the Audio-Physics Sensitivity Test (APST) and introduce a novel metric, the
        <strong>Contrastive Physical Response Score (CPRS)</strong>, which quantifies the acoustic
        consistency between generated videos and their real-world counterparts. We conduct a
        comprehensive evaluation of 17 state-of-the-art (SOTA) models across T2AV, I2AV, and V2A tasks,
        along with human studies involving 74 participants, which shows a strong positive correlation
        with the CPRS metric. Our results reveal that even leading commercial models struggle with
        fundamental audio-physical phenomena, exposing a critical gap beyond audio-visual synchronization
        and pointing to future research directions. We hope PhyAVBench will serve as a foundation for
        advancing physically grounded audio-visual generation. Prompts, ground-truth, and generated video
        samples are available at
        <a href="https://imxtx.github.io/PhyAVBench/">https://imxtx.github.io/PhyAVBench/</a>.
      </p>
    </details>
    <div class="research-grid">
      <figure
        v-for="item in figures"
        :id="item.image === 'radar' ? 'results' : undefined"
        :key="item.image"
      >
        <h2 v-if="item.image === 'radar'">Results</h2>
        <h3 v-else>{{ item.title }}</h3>
        <figcaption>{{ item.caption }}</figcaption>
        <button class="illustration" :aria-label="'Enlarge ' + item.title" @click="enlarge(item)">
          <img
            :src="base + 'images/' + item.image + '.png'"
            :width="item.width"
            :height="item.height"
            :alt="item.title"
            loading="lazy"
            decoding="async"
          />
          <Expand />
        </button>
      </figure>
    </div>
    <ComparisonWithExistingBenchmarks />
    <dialog ref="viewer" class="viewer" aria-label="Research figure" @click.self="viewer?.close()">
      <template v-if="selected">
        <div class="spread">
          <a :href="base + 'images/' + selected.image + '.png'" target="_blank" rel="noopener"
            >{{ selected.title }} <ArrowUpRight :size="16"
          /></a>
          <button aria-label="Close figure" class="icon" @click="viewer?.close()"><X /></button>
        </div>
        <img :src="base + 'images/' + selected.image + '.png'" :alt="selected.title" />
      </template>
    </dialog>
  </section>
  <section class="wrap block" id="citation">
    <div class="spread">
      <h2>Citation</h2>
      <button class="btn" @click="copyCitation" aria-live="polite">
        <Check v-if="copied" /><Copy v-else /> {{ copied ? 'Copied' : 'Copy BibTeX' }}
      </button>
    </div>
    <p v-if="manualCopy" role="status">Select the text below to copy the citation.</p>
    <pre><code>{{ citation }}</code></pre>
  </section>
</template>

<style scoped>
.lead {
  max-width: 840px;
  margin: 22px 0;
  font-size: clamp(18px, 1.65vw, 24px);
  line-height: 1.5;
  letter-spacing: -0.035em;
}
details {
  padding: 18px 0;
  border-block: 1px solid var(--line);
}
summary {
  cursor: pointer;
  font-weight: 540;
}
details p {
  margin: 18px 0;
  line-height: 1.8;
  color: #43433f;
}
details a {
  color: #a53210;
}
.research-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 36px;
  margin: 42px 0 50px;
}
figure {
  display: flex;
  flex-direction: column;
  gap: 16px;
  min-width: 0;
}
figcaption {
  max-width: 810px;
  line-height: 1.65;
  color: var(--muted);
}
#results {
  grid-column: 1/-1;
  border-top: 1px solid var(--line);
  padding-top: 60px;
  margin-top: 26px;
}
.illustration {
  margin-top: auto;
  position: relative;
  border-radius: 14px;
  padding: 18px;
  background: white;
  border: 1px solid var(--line);
  cursor: zoom-in;
}
.illustration:hover {
  border-color: #999;
}
.illustration img {
  width: 100%;
  aspect-ratio: 1.85;
  object-fit: contain;
}
#results img {
  aspect-ratio: auto;
}
.illustration svg {
  position: absolute;
  top: 6px;
  right: 6px;
  width: 30px;
  height: 30px;
  padding: 6px;
  background: #fff;
  border: 1px solid var(--line);
  border-radius: 8px;
}
.viewer {
  width: min(96vw, 1500px);
  padding: 18px;
}
.viewer img {
  margin: 12px auto 0;
  max-height: 75vh;
  object-fit: contain;
}
pre {
  margin-top: 26px;
  padding: clamp(20px, 3vw, 40px);
  border-radius: 15px;
  background: #20201f;
  color: #f7f4ee;
  font: 14px/1.85 var(--mono);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
@media (max-width: 800px) {
  .research-grid {
    grid-template-columns: 100%;
  }
  .illustration {
    padding: 10px;
  }
  pre {
    font-size: 12px;
  }
}
</style>
