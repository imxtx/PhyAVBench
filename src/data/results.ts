// PhyAVBench, arXiv:2512.23994v5, Table 2. null = not applicable for V2A.
export const tasks = {
  T2AV: 'Text-to-Audio-Video',
  I2AV: 'Image-to-Audio-Video',
  V2A: 'Video-to-Audio',
}
export type Task = keyof typeof tasks

export const metricGroups = [
  { label: 'Physics', keys: ['CPRS'] },
  { label: 'AV quality', keys: ['FVD', 'KVD', 'FAD'] },
  { label: 'Semantic consistency', keys: ['TV-IB', 'TA-IB', 'CLIP', 'CLAP'] },
  { label: 'AV synchronization', keys: ['AV-IB', 'DeSync', 'AVH', 'Javis'] },
] as const

export type Metric = (typeof metricGroups)[number]['keys'][number]
export const lowerIsBetter = new Set<Metric>(['FVD', 'KVD', 'FAD', 'DeSync'])

type Result = {
  model: string
  task: Task
  commercial: boolean
  scores: Record<Metric, number | null>
}

export const results: Result[] = [
  {
    model: 'Sora 2', task: 'T2AV', commercial: true,
    scores: {
      FVD: 578.70, KVD: 72.04, FAD: 4.25,
      'TV-IB': 0.3415, 'TA-IB': 0.2028, CLIP: 0.2713, CLAP: 0.3592,
      'AV-IB': 0.2137, DeSync: 0.0370, AVH: 0.2118, Javis: 0.1803, CPRS: 0.4512,
    },
  },
  {
    model: 'Wan 2.6', task: 'T2AV', commercial: true,
    scores: {
      FVD: 656.62, KVD: 108.25, FAD: 1.48,
      'TV-IB': 0.3434, 'TA-IB': 0.1820, CLIP: 0.2792, CLAP: 0.3858,
      'AV-IB': 0.2143, DeSync: 0.2645, AVH: 0.2141, Javis: 0.1846, CPRS: 0.4120,
    },
  },
  {
    model: 'Seedance 1.5 Pro', task: 'T2AV', commercial: true,
    scores: {
      FVD: 968.03, KVD: 315.38, FAD: 3.09,
      'TV-IB': 0.3274, 'TA-IB': 0.2258, CLIP: 0.2663, CLAP: 0.3600,
      'AV-IB': 0.2794, DeSync: 0.0240, AVH: 0.2754, Javis: 0.2412, CPRS: 0.4044,
    },
  },
  {
    model: 'Kling v2.6', task: 'T2AV', commercial: true,
    scores: {
      FVD: 737.52, KVD: 162.64, FAD: 1.48,
      'TV-IB': 0.3373, 'TA-IB': 0.2172, CLIP: 0.2725, CLAP: 0.4252,
      'AV-IB': 0.2654, DeSync: 0.2070, AVH: 0.2756, Javis: 0.2355, CPRS: 0.3718,
    },
  },
  {
    model: 'Veo 3.1', task: 'T2AV', commercial: true,
    scores: {
      FVD: 755.51, KVD: 189.83, FAD: 3.48,
      'TV-IB': 0.3394, 'TA-IB': 0.1886, CLIP: 0.2723, CLAP: 0.3393,
      'AV-IB': 0.2136, DeSync: 0.0160, AVH: 0.2211, Javis: 0.1950, CPRS: 0.3563,
    },
  },
  {
    model: 'Ovi', task: 'T2AV', commercial: false,
    scores: {
      FVD: 529.44, KVD: 238.87, FAD: 2.70,
      'TV-IB': 0.3113, 'TA-IB': 0.0930, CLIP: 0.2625, CLAP: 0.2635,
      'AV-IB': 0.1509, DeSync: 0.3472, AVH: 0.1578, Javis: 0.1355, CPRS: 0.3290,
    },
  },
  {
    model: 'LTX', task: 'T2AV', commercial: false,
    scores: {
      FVD: 682.38, KVD: 175.86, FAD: 5.76,
      'TV-IB': 0.3127, 'TA-IB': 0.1083, CLIP: 0.2619, CLAP: 0.2583,
      'AV-IB': 0.1178, DeSync: 0.2531, AVH: 0.1332, Javis: 0.1039, CPRS: 0.3235,
    },
  },
  {
    model: 'JavisDiT', task: 'T2AV', commercial: false,
    scores: {
      FVD: 656.82, KVD: 244.63, FAD: 3.29,
      'TV-IB': 0.3156, 'TA-IB': 0.1350, CLIP: 0.2610, CLAP: 0.2906,
      'AV-IB': 0.1293, DeSync: 0.2893, AVH: 0.1320, Javis: 0.1148, CPRS: 0.2938,
    },
  },
  {
    model: 'JavisDiT++', task: 'T2AV', commercial: false,
    scores: {
      FVD: 474.62, KVD: 76.89, FAD: 4.55,
      'TV-IB': 0.3296, 'TA-IB': 0.1506, CLIP: 0.2689, CLAP: 0.3031,
      'AV-IB': 0.1553, DeSync: 0.5427, AVH: 0.1776, Javis: 0.1498, CPRS: 0.2844,
    },
  },
  {
    model: 'MOVA', task: 'I2AV', commercial: false,
    scores: {
      FVD: 157.43, KVD: 14.17, FAD: 1.37,
      'TV-IB': 0.3116, 'TA-IB': 0.1859, CLIP: 0.2676, CLAP: 0.3404,
      'AV-IB': 0.2116, DeSync: 0.7799, AVH: 0.2110, Javis: 0.1679, CPRS: 0.3613,
    },
  },
  {
    model: 'LTX', task: 'I2AV', commercial: false,
    scores: {
      FVD: 254.35, KVD: 45.99, FAD: 7.53,
      'TV-IB': 0.3100, 'TA-IB': 0.1077, CLIP: 0.2644, CLAP: 0.1911,
      'AV-IB': 0.0964, DeSync: 0.2984, AVH: 0.1010, Javis: 0.0772, CPRS: 0.3285,
    },
  },
  {
    model: 'Ovi', task: 'I2AV', commercial: false,
    scores: {
      FVD: 122.79, KVD: 7.46, FAD: 3.15,
      'TV-IB': 0.3049, 'TA-IB': 0.0911, CLIP: 0.2645, CLAP: 0.2617,
      'AV-IB': 0.1526, DeSync: 0.3410, AVH: 0.1579, Javis: 0.1373, CPRS: 0.3198,
    },
  },
  {
    model: 'UniVerse-1', task: 'I2AV', commercial: false,
    scores: {
      FVD: 340.20, KVD: 32.14, FAD: 5.84,
      'TV-IB': 0.2573, 'TA-IB': 0.0834, CLIP: 0.2338, CLAP: 0.1575,
      'AV-IB': 0.0792, DeSync: 0.7269, AVH: 0.0806, Javis: 0.0565, CPRS: 0.2729,
    },
  },
  {
    model: 'MMAudio', task: 'V2A', commercial: false,
    scores: {
      FVD: null, KVD: null, FAD: 1.36,
      'TV-IB': 0.2945, 'TA-IB': 0.2330, CLIP: 0.2632, CLAP: 0.3890,
      'AV-IB': 0.2684, DeSync: 0.3165, AVH: 0.2697, Javis: 0.2200, CPRS: 0.4003,
    },
  },
  {
    model: 'HunyuanVideo-Foley', task: 'V2A', commercial: false,
    scores: {
      FVD: null, KVD: null, FAD: 1.64,
      'TV-IB': 0.2950, 'TA-IB': 0.2164, CLIP: 0.2636, CLAP: 0.3695,
      'AV-IB': 0.2721, DeSync: 0.3072, AVH: 0.2727, Javis: 0.2260, CPRS: 0.3896,
    },
  },
  {
    model: 'ThinkSound', task: 'V2A', commercial: false,
    scores: {
      FVD: null, KVD: null, FAD: 1.60,
      'TV-IB': 0.2950, 'TA-IB': 0.1582, CLIP: 0.2634, CLAP: 0.3412,
      'AV-IB': 0.1874, DeSync: 0.9284, AVH: 0.1941, Javis: 0.1458, CPRS: 0.3186,
    },
  },
  {
    model: 'FoleyCrafter', task: 'V2A', commercial: false,
    scores: {
      FVD: null, KVD: null, FAD: 1.88,
      'TV-IB': 0.2945, 'TA-IB': 0.2204, CLIP: 0.2627, CLAP: 0.3185,
      'AV-IB': 0.2520, DeSync: 0.9016, AVH: 0.2580, Javis: 0.2101, CPRS: 0.3019,
    },
  },
]

// Table 3: Pearson correlation with mean PVR-MOS across T2AV models.
export const correlations = [
  { metric: '−FAD', r: 0.51 },
  { metric: 'TA-IB', r: 0.77 },
  { metric: 'CLAP', r: 0.86 },
  { metric: 'AV-IB', r: 0.76 },
  { metric: '−DeSync', r: 0.60 },
  { metric: 'AVH', r: 0.72 },
  { metric: 'Javis', r: 0.71 },
  { metric: 'CPRS', r: 0.92 },
]
