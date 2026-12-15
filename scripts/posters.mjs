// Regenerate sample thumbnails with Node and FFmpeg when videos change.
import { mkdirSync, readdirSync } from 'node:fs'
import { execFileSync } from 'node:child_process'

const root = 'public/videos480p'
for (const folder of readdirSync(root, { withFileTypes: true })) {
  if (!folder.isDirectory()) continue
  const target = 'public/posters/' + folder.name
  mkdirSync(target, { recursive: true })
  for (const file of readdirSync(root + '/' + folder.name)) {
    if (!file.endsWith('.mp4')) continue
    execFileSync('ffmpeg', [
      '-loglevel',
      'error',
      '-y',
      '-ss',
      '1.2',
      '-i',
      root + '/' + folder.name + '/' + file,
      '-frames:v',
      '1',
      '-vf',
      'scale=480:-2',
      '-q:v',
      '6',
      target + '/' + file.replace(/mp4$/, 'jpg'),
    ])
  }
}
