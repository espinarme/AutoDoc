import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { chmod, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  CodexCliProvider,
  RoutedLlmProvider,
  checkCodexCliStatus,
  resolveCodexBinary,
  runCodexExec,
  stripMarkdownCodeFences
} from '../codex-cli'
import { OllamaProvider } from '../llm'
import type { AiEngine } from '../../../shared/types'

describe('codex-cli service', () => {
  let tempDir: string
  let mockCodexPath: string
  const originalCodexEnv = process.env.AUTODOC_CODEX_BIN

  beforeEach(async () => {
    tempDir = await mkdtemp(join(tmpdir(), 'autodoc-codex-test-'))
    mockCodexPath = join(tempDir, 'codex')
  })

  afterEach(async () => {
    if (originalCodexEnv === undefined) delete process.env.AUTODOC_CODEX_BIN
    else process.env.AUTODOC_CODEX_BIN = originalCodexEnv
    await rm(tempDir, { recursive: true, force: true })
  })

  async function writeMockCodex(scriptBody: string): Promise<void> {
    await writeFile(mockCodexPath, `#!/bin/sh\n${scriptBody}\n`, 'utf8')
    await chmod(mockCodexPath, 0o755)
    process.env.AUTODOC_CODEX_BIN = mockCodexPath
  }

  it('strips markdown JSON code fences cleanly', () => {
    expect(stripMarkdownCodeFences('```json\n{"ok":true}\n```')).toBe('{"ok":true}')
    expect(stripMarkdownCodeFences('{"ok":true}')).toBe('{"ok":true}')
  })

  it('resolves AUTODOC_CODEX_BIN and detects missing binary', async () => {
    process.env.AUTODOC_CODEX_BIN = join(tempDir, 'nonexistent-codex')
    expect(resolveCodexBinary()).toBeNull()
    expect(await checkCodexCliStatus()).toMatchObject({
      installed: false,
      authenticated: false,
      binaryPath: null
    })

    await writeMockCodex('echo "codex-cli 0.99.0"')
    expect(resolveCodexBinary()).toBe(mockCodexPath)
  })

  it('reports installed and authenticated status from codex login status', async () => {
    await writeMockCodex(`
if [ "$1" = "--version" ]; then
  echo "codex-cli 0.99.0"
  exit 0
fi
if [ "$1" = "login" ] && [ "$2" = "status" ]; then
  echo "Logged in using ChatGPT"
  exit 0
fi
exit 1
`)
    const status = await checkCodexCliStatus()
    expect(status).toEqual({
      installed: true,
      authenticated: true,
      binaryPath: mockCodexPath,
      version: 'codex-cli 0.99.0',
      authDetail: 'Logged in using ChatGPT'
    })
  })

  it('reports unauthenticated when codex login status says not logged in', async () => {
    await writeMockCodex(`
if [ "$1" = "--version" ]; then
  echo "codex-cli 0.99.0"
  exit 0
fi
if [ "$1" = "login" ] && [ "$2" = "status" ]; then
  echo "Not logged in" >&2
  exit 1
fi
exit 1
`)
    const status = await checkCodexCliStatus()
    expect(status.installed).toBe(true)
    expect(status.authenticated).toBe(false)
  })

  it('runs codex exec with read-only sandbox, reads -o file, and passes prompt on stdin', async () => {
    const argsLog = join(tempDir, 'args.txt')
    const stdinLog = join(tempDir, 'stdin.txt')
    await writeMockCodex(`
OUT_FILE=""
printf '%s\\n' "$@" > "${argsLog}"
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then
    shift
    OUT_FILE="$1"
  fi
  shift
done
cat > "${stdinLog}"
printf '{"overview":"Done"}' > "$OUT_FILE"
`)
    const response = await runCodexExec({
      prompt: 'Summarize this meeting',
      model: 'gpt-5.4'
    })
    expect(response).toBe('{"overview":"Done"}')

    const { readFile } = await import('node:fs/promises')
    const capturedArgs = (await readFile(argsLog, 'utf8')).trim().split('\n')
    expect(capturedArgs).toContain('exec')
    expect(capturedArgs).toContain('--skip-git-repo-check')
    expect(capturedArgs).toContain('read-only')
    expect(capturedArgs).toContain('-m')
    expect(capturedArgs).toContain('gpt-5.4')
    expect(capturedArgs[capturedArgs.length - 1]).toBe('-')
    expect(await readFile(stdinLog, 'utf8')).toBe('Summarize this meeting')
  })

  it('streams JSONL deltas during Ask AI streamChat', async () => {
    await writeMockCodex(`
OUT_FILE=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then
    shift
    OUT_FILE="$1"
  fi
  shift
done
cat > /dev/null
printf '%s\\n' '{"type":"agent_message_delta","delta":"Hello "}'
printf '%s\\n' '{"type":"agent_message_delta","delta":"world"}'
printf 'Hello world' > "$OUT_FILE"
`)
    const provider = new CodexCliProvider()
    const chunks: string[] = []
    const answer = await provider.streamChat({
      system: 'Be concise.',
      messages: [{ role: 'user', content: 'Hi' }],
      onChunk: (chunk) => chunks.push(chunk)
    })

    expect(chunks).toEqual(['Hello ', 'world'])
    expect(answer).toBe('Hello world')
  })

  it('summarizes a meeting transcript into grounded MeetingSegments with timestamps', async () => {
    await writeMockCodex(`
OUT_FILE=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then
    shift
    OUT_FILE="$1"
  fi
  shift
done
cat > /dev/null
cat << 'EOF' > "$OUT_FILE"
\`\`\`json
{
  "decisions": [
    {
      "t": "Release Plan",
      "h": "Approve Friday beta release",
      "c": "The team decided to ship the beta release on Friday morning.",
      "s": 2,
      "e": 2
    }
  ],
  "action_items": [
    {
      "t": "Release Plan",
      "h": "Share release notes",
      "c": "Share the release notes by Thursday afternoon.",
      "o": "Me",
      "l": "Thursday",
      "s": 3,
      "e": 3
    }
  ],
  "information": [],
  "discussion": [],
  "status_updates": []
}
\`\`\`
EOF
`)
    const provider = new CodexCliProvider('gpt-5.4')
    const segments = await provider.summarize(
      'meeting-codex',
      "[00:00] [them] Welcome everyone.\n[00:15] [them] We decided to ship the beta release on Friday morning.\n[00:32] [me] I'll share the release notes by Thursday afternoon.",
      undefined,
      5
    )

    expect(segments.decisions).toHaveLength(1)
    expect(segments.decisions[0]).toMatchObject({
      title: 'Approve Friday beta release',
      sourceStartMs: 15_000,
      sourceEndMs: 15_000
    })
    expect(segments.actionItems).toHaveLength(1)
    expect(segments.actionItems[0]).toMatchObject({
      title: 'Share release notes',
      assignee: 'Me',
      sourceStartMs: 32_000
    })
  })

  it('routes calls dynamically between CodexCliProvider and OllamaProvider', async () => {
    let engine: AiEngine = 'codex'
    const codex = new CodexCliProvider('gpt-5.4')
    const ollama = new OllamaProvider('http://127.0.0.1:11434', 'qwen3:8b')
    const codexSpy = vi.spyOn(codex, 'completePrompt').mockResolvedValue('codex-ok')
    const ollamaSpy = vi.spyOn(ollama, 'completePrompt').mockResolvedValue('ollama-ok')

    const router = new RoutedLlmProvider(() => engine, codex, ollama)
    expect(router.getModel()).toBe('gpt-5.4')
    expect(
      await router.completePrompt('hello', {
        num_ctx: 4096,
        num_predict: 100,
        temperature: 0,
        seed: 1
      })
    ).toBe('codex-ok')
    expect(codexSpy).toHaveBeenCalledOnce()

    engine = 'ollama'
    expect(router.getModel()).toBe('qwen3:8b')
    expect(
      await router.completePrompt('hello', {
        num_ctx: 4096,
        num_predict: 100,
        temperature: 0,
        seed: 1
      })
    ).toBe('ollama-ok')
    expect(ollamaSpy).toHaveBeenCalledOnce()
  })
})
