<script setup lang="ts">
import { computed, ref, onMounted } from 'vue'
import { ArrowLeft, ArrowRight, ChevronDown, Headphones, ChartNoAxesColumn } from 'lucide-vue-next'
import MediaPlayer from './MediaPlayer.vue'

type Group = {
  id: string
  prompt_a: string
  prompt_b: string
  ref_video_a: string
  ref_video_b: string
}

const scenes: Record<string, string> = {
  m02_c07_t19_s02_g001: 'Pouring liquids',
  m01_c03_t08_s02_g011: 'Typing speed',
  m01_c01_t02_s02_g002: 'Object impact',
  m02_c05_t15_s02_g009: 'Water flow',
  m03_c11_t31_s02_g033: 'Underwater sound',
  m04_c13_t34_s01_g021: 'Listening distance',
  m05_c17_t42_s02_g034: 'Glass resonance',
  m05_c18_t45_s02_g020: 'Click rhythm',
  m06_c20_t48_s02_g019: 'Kettle fill level',
}

const models: Record<string, string> = {
  gt: 'Ground truth',
  sora2: 'Sora 2',
  'wan2.6': 'Wan 2.6',
  'seedance-1-5-pro': 'Seedance 1.5 Pro',
  'klingv2-6': 'Kling v2.6',
  'veo3.1': 'Veo 3.1',
  ovi: 'Ovi',
  ltx: 'LTX',
  javisdit: 'JavisDiT',
  'javisdit++': 'JavisDiT++',
}

const groups = ref<Group[]>([])
const index = ref(0)
const model = ref('sora2')
const showMel = ref(false)
const error = ref(false)
const base = import.meta.env.BASE_URL
const current = computed(() => groups.value[index.value])

async function loadGroups() {
  error.value = false
  try {
    const result = await fetch(base + 'videos480p/10_groups.jsonl')
    if (!result.ok) throw new Error()
    const order = Object.keys(scenes)
    groups.value = (await result.text())
      .trim()
      .split(/\r?\n/)
      .map((line) => JSON.parse(line) as Group)
      .sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id))
  } catch {
    error.value = true
  }
}
onMounted(loadGroups)

function move(step: number) {
  index.value = (index.value + step + groups.value.length) % groups.value.length
}

function path(group: Group, folder: string, variant: 'a' | 'b') {
  const file =
    folder === 'gt' ? group[variant === 'a' ? 'ref_video_a' : 'ref_video_b'] : group.id + '_' + variant
  return folder + '/' + file
}
const variants = ['a', 'b'] as const
</script>

<template>
  <section id="samples" class="wrap block">
    <div class="spread sample-title">
      <h2>Sample explorer</h2>
      <span class="hint"><Headphones :size="17" /> Headphones recommended</span>
    </div>
    <div v-if="error" role="alert">
      Could not load samples. <button class="btn" @click="loadGroups">Retry</button>
    </div>
    <p v-else-if="!current" role="status">Loading samples…</p>
    <template v-else>
      <div class="tools">
        <div class="stepper">
          <button class="icon" aria-label="Previous scene" @click="move(-1)"><ArrowLeft /></button>
          <label class="pick">
            <span
              >{{ String(index + 1).padStart(2, '0') }} /
              {{ String(groups.length).padStart(2, '0') }}</span
            >
            <select v-model="index" aria-label="Sample scene">
              <option v-for="(item, i) in groups" :key="item.id" :value="i">
                {{ scenes[item.id] || item.id }}
              </option>
            </select>
            <ChevronDown />
          </label>
          <button class="icon" aria-label="Next scene" @click="move(1)"><ArrowRight /></button>
        </div>
        <label class="pick model">
          <span>Compare with</span>
          <select v-model="model" aria-label="Comparison model">
            <option
              v-for="(name, key) in models"
              :key="key"
              :value="key"
              :hidden="key === 'gt'"
              :disabled="key === 'gt'"
            >
              {{ name }}
            </option>
          </select>
          <ChevronDown />
        </label>
        <button class="btn mel" :aria-pressed="showMel" @click="showMel = !showMel">
          <ChartNoAxesColumn /> <span>Spectrograms</span><i />
        </button>
      </div>
      <div class="pairs" :key="current.id">
        <article v-for="variant in variants" :key="variant">
          <div class="prompt">
            <b>{{ variant.toUpperCase() }}</b>
            <p>
              <template
                v-for="(chunk, i) in current[variant === 'a' ? 'prompt_a' : 'prompt_b'].split('**')"
                :key="i"
                ><strong v-if="i % 2">{{ chunk }}</strong
                ><template v-else>{{ chunk }}</template></template
              >
            </p>
          </div>
          <div class="clips">
            <figure v-for="folder in ['gt', model]" :key="folder">
              <figcaption>{{ models[folder] }}</figcaption>
              <MediaPlayer
                :src="base + 'videos480p/' + path(current, folder, variant) + '.mp4'"
                :poster="base + 'posters/' + path(current, folder, variant) + '.jpg'"
                :label="'Play ' + models[folder] + ' sample ' + variant.toUpperCase()"
              />
              <img
                v-if="showMel"
                :src="base + 'mels/' + path(current, folder, variant) + '.png'"
                :alt="models[folder] + ' mel spectrogram ' + variant"
                width="1000"
                height="400"
                decoding="async"
              />
            </figure>
          </div>
        </article>
      </div>
      <p class="group-id">Group {{ current.id }}</p>
    </template>
  </section>
</template>

<style scoped>
.hint {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 13px;
  color: var(--muted);
}
.tools {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  margin: 28px 0 20px;
}
.stepper {
  display: flex;
  gap: 7px;
}
.pick {
  position: relative;
  display: flex;
  align-items: center;
  gap: 12px;
  height: 44px;
  padding-left: 14px;
  border: 1px solid #cecec7;
  border-radius: 10px;
}
.pick span,
.group-id {
  font: 12px var(--mono);
  color: var(--muted);
}
.pick span {
  pointer-events: none;
  white-space: nowrap;
}
.pick select {
  font-size: 14px;
  font-weight: 550;
  appearance: none;
  height: 100%;
  padding: 0 33px 0 0;
}
.pick svg {
  position: absolute;
  width: 16px;
  right: 11px;
  pointer-events: none;
}
.pick:hover {
  border-color: #999;
}
.model {
  margin-left: auto;
}
.model span {
  font:
    13px Inter,
    sans-serif;
}
.mel {
  border-color: transparent;
  padding-inline: 10px;
}
.mel i {
  display: flex;
  width: 30px;
  height: 18px;
  padding: 3px;
  background: #bfbfb8;
  border-radius: 15px;
}
.mel i::before {
  content: '';
  background: white;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  transition: transform 0.2s;
}
.mel[aria-pressed='true'] i {
  background: var(--accent);
}
.mel[aria-pressed='true'] i::before {
  transform: translateX(12px);
}
.pairs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px;
}
article {
  padding: 22px;
  border: 1px solid var(--line);
  border-radius: 17px;
  background: white;
  display: flex;
  flex-direction: column;
  gap: 20px;
}
.prompt {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  line-height: 1.55;
  font-size: 15px;
  color: #41413e;
}
.prompt b {
  flex: none;
  width: 30px;
  height: 30px;
  display: grid;
  place-items: center;
  background: #fce6da;
  color: #ad370b;
  border-radius: 8px;
}
article:nth-child(2) b {
  background: #e4e9fc;
  color: #304c90;
}
strong {
  color: var(--ink);
  font-weight: 650;
}
.clips {
  margin-top: auto;
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(2, minmax(0, 1fr));
}
figcaption {
  font-size: 13px;
  font-weight: 550;
  margin-bottom: 9px;
}
figure img {
  margin-top: 8px;
  border-radius: 5px;
}
.group-id {
  margin-top: 14px;
  text-align: right;
}
@media (max-width: 1000px) {
  .pairs {
    grid-template-columns: minmax(0, 1fr);
  }
  .model {
    margin-left: 0;
  }
}
@media (max-width: 760px) {
  .sample-title {
    align-items: start;
    flex-direction: column;
    gap: 8px;
  }
  .tools {
    gap: 10px;
    margin: 20px 0 14px;
  }
  .stepper {
    width: 100%;
  }
  .pick {
    flex: auto;
    min-width: 0;
    justify-content: space-between;
    height: 40px;
  }
  .pick select {
    font-size: 13px;
    min-width: 0;
  }
  .model span {
    display: none;
  }
  .model select {
    width: 100%;
  }
  .mel {
    height: 40px;
    padding: 0 3px;
  }
  .mel svg {
    display: none;
  }
  article {
    padding: 15px;
    gap: 14px;
  }
  .prompt {
    font-size: 14px;
    gap: 10px;
  }
  .clips {
    gap: 8px;
  }
  figcaption {
    font-size: 12px;
  }
}
@media (max-width: 380px) {
  .stepper .pick span {
    display: none;
  }
  .stepper select {
    width: 100%;
  }
  .model {
    flex: 1;
    padding-left: 8px;
  }
  .mel {
    font-size: 12px;
  }
  .clips {
    grid-template-columns: 100%;
    gap: 16px;
  }
}
</style>
