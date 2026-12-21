<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import { ArrowUp, ArrowUpRight, Github, Menu, X } from 'lucide-vue-next'
import ProjectHeader from './components/ProjectHeader.vue'
import ProjectAbstract from './components/ProjectAbstract.vue'
import SampleExplorer from './components/SampleExplorer.vue'
import Research from './components/Research.vue'

const sections = ['Overview', 'Samples', 'Method', 'Results', 'Citation']
const active = ref('Overview')
const menuOpen = ref(false)
const menuButton = ref<HTMLButtonElement>()
let targets: HTMLElement[] = []

function updateSection() {
  const last = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2
  active.value = last
    ? 'Citation'
    : (sections[targets.filter((el) => el.getBoundingClientRect().top <= 130).length - 1] ?? 'Overview')
}

function closeMenu() {
  menuOpen.value = false
  menuButton.value?.focus()
}

onMounted(() => {
  targets = sections.map((name) => document.getElementById(name.toLowerCase())!)
  updateSection()
  window.addEventListener('scroll', updateSection, { passive: true })
})
onUnmounted(() => window.removeEventListener('scroll', updateSection))
</script>

<template>
  <header class="site-header" @keydown.esc="closeMenu">
    <div class="wrap header-row">
      <a class="brand" href="#overview" @click="menuOpen = false">
        <svg viewBox="0 0 38 34" width="38" height="34" aria-hidden="true">
          <path
            d="M2 15v4 M7.5 10v14 M13 5v24 M18.5 12v10 M24 2v30 M29.5 8v18 M35 14v6"
            stroke="var(--accent)"
            stroke-width="3.6"
            stroke-linecap="round"
          />
        </svg>
        PhyAVBench
      </a>
      <nav id="navigation" aria-label="Page sections" :class="{ open: menuOpen }">
        <a
          v-for="item in sections"
          :key="item"
          :href="'#' + item.toLowerCase()"
          :aria-current="item === active ? 'location' : undefined"
          @click="menuOpen = false"
          >{{ item }}</a
        >
      </nav>
      <a class="github" href="https://github.com/imxtx/PhyAVBench" target="_blank" rel="noopener">
        <Github :size="18" /> GitHub <ArrowUpRight :size="15" />
      </a>
      <button
        class="mobile-nav"
        ref="menuButton"
        aria-controls="navigation"
        aria-label="Toggle menu"
        :aria-expanded="menuOpen"
        @click="menuOpen = !menuOpen"
      >
        <X v-if="menuOpen" /><Menu v-else />
      </button>
    </div>
  </header>
  <main @click="menuOpen = false">
    <ProjectHeader />
    <ProjectAbstract />
    <SampleExplorer />
    <Research />
  </main>
  <footer class="wrap">
    <div>
      <strong>PhyAVBench</strong>
      <a href="https://github.com/imxtx/PhyAVBench/blob/gh-pages/LICENSE">MITNC-1.0</a>
    </div>
    <a href="#overview">Back to top <ArrowUp :size="16" /></a>
  </footer>
</template>
