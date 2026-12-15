<script setup lang="ts">
import { nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { Download, LoaderCircle, Play, RotateCcw } from 'lucide-vue-next'

defineProps<{ src: string; poster: string; label: string; overview?: boolean }>()
// RMS levels in 100 equal windows of the overview soundtrack.
const levels = [
  29, 31, 30, 24, 18, 33, 34, 34, 26, 27, 21, 12, 26, 33, 32, 24, 33, 17, 32, 33, 21, 22, 18, 33, 16, 18,
  32, 28, 29, 28, 23, 34, 32, 22, 35, 36, 27, 25, 34, 28, 24, 32, 27, 30, 29, 30, 29, 27, 30, 29, 27, 32,
  33, 31, 30, 34, 26, 27, 28, 34, 23, 34, 36, 25, 31, 20, 34, 29, 34, 32, 29, 25, 33, 28, 31, 26, 30, 33,
  30, 28, 24, 29, 28, 34, 31, 35, 14, 28, 34, 24, 29, 28, 27, 30, 31, 21, 34, 30, 33, 23,
]
const waveform = levels
  .map((v, i) => {
    const height = 2 + 34 * (v / 36) ** 3
    return 'M' + (i * 3 + 1) + ' ' + (20 - height / 2) + 'v' + height
  })
  .join('')

const video = ref<HTMLVideoElement>()
const started = ref(false)
const waiting = ref(false)
const failed = ref(false)

// Only active players need an observer. Pause when scrolled fully out of view.
watch(video, (player, _, onCleanup) => {
  if (!player || !('IntersectionObserver' in window)) return
  const observer = new IntersectionObserver((entries) => {
    if (
      entries.some((entry) => !entry.isIntersecting) &&
      !document.pictureInPictureElement &&
      !document.fullscreenElement
    ) {
      player.pause()
    }
  })
  observer.observe(player)
  onCleanup(() => observer.disconnect())
})

async function start() {
  failed.value = false
  started.value = true
  waiting.value = true
  await nextTick()
  const player = video.value
  if (!player) return
  player.focus({ preventScroll: true })
  try {
    await player.play()
  } catch {
    waiting.value = false
    if (player.error) failed.value = true
  }
}

function onError() {
  failed.value = true
  waiting.value = false
}

function pauseOthers() {
  document.querySelectorAll('video').forEach((el) => {
    if (el !== video.value && !el.paused) el.pause()
  })
}

onBeforeUnmount(() => {
  const player = video.value
  if (!player) return
  player.pause()
  player.removeAttribute('src')
  player.load()
})
</script>

<template>
  <div class="player" :class="{ overview }">
    <button
      v-if="!started || failed"
      class="cover"
      :aria-label="failed ? 'Retry ' + label : label"
      @click="start"
    >
      <img
        :src="poster"
        alt=""
        :loading="overview ? 'eager' : 'lazy'"
        :fetchpriority="overview ? 'high' : 'auto'"
      />
      <span class="play-overlay">
        <span class="play-circle"><RotateCcw v-if="failed" /><Play v-else fill="currentColor" /></span>
        <span v-if="failed">Playback failed. Retry</span>
        <template v-else-if="overview">
          <span>{{ label }}</span>
          <svg class="wave" viewBox="0 0 300 40" preserveAspectRatio="none" aria-hidden="true">
            <path :d="waveform" />
          </svg>
          <span class="duration">03:17</span>
        </template>
      </span>
    </button>
    <video
      v-else
      ref="video"
      :src="src"
      :aria-label="label"
      :poster="poster"
      playsinline
      controls
      @play="pauseOthers"
      @playing="waiting = false"
      @waiting="waiting = true"
      @canplay="waiting = false"
      @pause="waiting = false"
      @error="onError"
    />
    <LoaderCircle v-if="waiting" class="loading" aria-label="Loading video" />
    <a
      v-if="overview && (!started || failed)"
      :href="src"
      download
      class="download"
      aria-label="Download video (48 MB)"
      title="Download MP4 · 48 MB"
    >
      <Download :size="17" />
    </a>
  </div>
</template>

<style scoped>
.player {
  position: relative;
  aspect-ratio: 16 / 10;
  background: #171717;
  overflow: hidden;
  border-radius: 12px;
}
.overview {
  border-radius: 22px;
}
.cover,
img,
video {
  display: block;
  width: 100%;
  height: 100%;
}
.cover {
  position: absolute;
  inset: 0;
  color: white;
}
.cover:focus-visible {
  outline-offset: -4px;
}
img {
  object-fit: cover;
  transition: transform 0.55s;
}
.cover:hover img {
  transform: scale(1.035);
}
video {
  position: absolute;
  inset: 0;
  background: black;
}
.play-overlay {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 13px;
  background: #0002;
}
.overview .play-overlay {
  top: auto;
  padding: 68px 5% 4.6%;
  background: linear-gradient(transparent, #000c 85%);
  font-size: 15px;
  font-weight: 560;
}
.play-circle,
.download {
  display: grid;
  place-items: center;
  border-radius: 50%;
  background: white;
  color: #171717;
  width: 47px;
  height: 47px;
  transition:
    color 0.2s,
    background 0.2s;
}
.play-circle svg {
  width: 19px;
  margin-left: 2px;
}
.cover:hover .play-circle,
.download:hover {
  background: var(--accent);
  color: white;
}
.download {
  position: absolute;
  top: 16px;
  right: 16px;
  width: 34px;
  height: 34px;
  background: #fff9;
}
.wave {
  min-width: 0;
  flex: 1;
  height: 36px;
  stroke: white;
  stroke-width: 1.5;
  margin: 0 6px;
  opacity: 0.85;
}
.duration {
  font: 13px var(--mono);
}
.loading {
  position: absolute;
  inset: 0;
  margin: auto;
  color: white;
  animation: spin 1s linear infinite;
  pointer-events: none;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
@media (max-width: 600px) {
  .overview {
    border-radius: 14px;
  }
  .overview .play-overlay {
    font-size: 13px;
    gap: 9px;
  }
  .play-circle {
    height: 38px;
    width: 38px;
  }
}
</style>
