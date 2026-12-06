import { execFile, spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { accessSync, constants as fsConstants, readdirSync } from 'node:fs'
import { readFile, unlink } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { delimiter, dirname, join } from 'node:path'
import { promisify } from 'node:util'
import type {
  AiEngine,
  CodexCliStatus,
  MeetingSegments,
  SegmentationActivity
} from '../../shared/types'
import type { LLMProvider, WriterChunkSkip } from './llm'
import { OllamaProvider } from './llm'
import { activeMeetingLanguage, appendMeetingLanguageDirective } from './notes-language'
import { logAutodocEvent } from './autodoc-log'

const execFileAsync = promisify(execFile)

const CODEX_CHUNK_CHARS = 48_000
const CODEX_CONTEXT_TOKENS = 128_000
const CODEX_EXEC_TIMEOUT_MS = 300_000
const CODEX_STATUS_TIMEOUT_MS = 5_000

const CODEX_NOTES_SYSTEM_PROMPT = `You are an expert executive meeting analyst. Extract thorough, accurate, high-signal meeting notes from this timestamped transcript. Return ONLY valid JSON with no markdown code fences or commentary.

GROUNDING & PRECISION:
- Use only explicit evidence in the transcript. Never guess, fabricate, or invent facts, decisions, names, owners, deadlines, metrics, or versions.
- Preserve spoken product names, technical terms, build labels, quantities, units, percentages, and rollout conditions accurately.
- Spoken digit sequences stay as plain numbers unless dots are spoken ("four four three" -> 443).
- Bind every number or percentage strictly to the metric named in its supporting lines.
- Separate distinct claims when their evidence spans differ or belong to different topics.
- Preserve uncertainty as uncertainty (tentative vs confirmed). Skip greetings, filler, small talk, and transcription noise.

SELECTION & COVERAGE:
- Capture all meaningful decisions, explicit action items/commitments, key facts/metrics, material tradeoffs/open questions, and concrete status updates across the transcript.
- Prefer clarity, specificity, and executive utility over redundant repetition. Never repeat the same point across multiple categories.
- Most sections have fewer decisions/action items than information; only use "decisions" for agreed choices and "action_items" for clear requests, assignments, or commitments.

CATEGORIES:
- decisions: explicit choices or agreed directions (not mere suggestions).
- action_items: clear requests, commitments, or assigned follow-ups. Include owner ("o") and deadline ("l") only when explicitly stated.
- information: grounded facts, metrics, context, architecture details, or results.
- discussion: material tradeoffs, disagreements, alternatives, or unresolved questions.
- status_updates: completed, in-progress, blocked, released, or pending work.

WRITING:
- Write concise, self-contained sentences (10-28 words) for content ("c") and a specific 3-8 word title ("h").
- Group into 3-7 broad, coherent meeting-specific topics ("t") in normal title text with spaces (never snake_case). Reuse existing topic labels whenever appropriate.

SPEAKER ATTRIBUTION:
- [me] making an explicit first-person commitment -> assignee ("o") may be "Me".
- [them] making a first-person commitment -> assignee ("o") stays null unless cited speech explicitly names a person.
- Named assignee only if that name appears in the cited assignment evidence.

LINE CITATIONS:
- Every transcript line begins with an integer line ID such as [L7].
- Set "s" and "e" to the integer line IDs of the first and last directly supporting lines (e.g. [L7] through [L9] -> "s":7,"e":9).
- Copy integer IDs only (never timestamps or milliseconds).

JSON SCHEMA (compact keys, return [] for empty categories, omit "o"/"l" unless explicit):
{"decisions":[],"action_items":[],"information":[{"t":"Topic Name","h":"Specific concise title","c":"Self-contained grounded sentence.","s":7,"e":9}],"discussion":[],"status_updates":[]}`

function isExecutableFile(filePath: string): boolean {
  try {
    accessSync(filePath, process.platform === 'win32' ? fsConstants.F_OK : fsConstants.X_OK)
    return true
  } catch {
    return false
  }
}

function getAugmentedSearchDirs(): string[] {
  const home = homedir()
  const dirs = new Set<string>()
  if (process.env.PATH) {
    for (const entry of process.env.PATH.split(delimiter)) {
      if (entry.trim()) dirs.add(entry.trim())
    }
  }
  if (process.platform === 'win32') {
    if (process.env.APPDATA) dirs.add(join(process.env.APPDATA, 'npm'))
    if (process.env.LOCALAPPDATA) dirs.add(join(process.env.LOCALAPPDATA, 'Programs', 'nodejs'))
    dirs.add(join(home, 'AppData', 'Roaming', 'npm'))
  } else {
    dirs.add('/opt/homebrew/bin')
    dirs.add('/usr/local/bin')
    dirs.add('/usr/bin')
    dirs.add(join(home, '.local', 'bin'))
    dirs.add(join(home, '.local', 'opt', 'node', 'bin'))
    dirs.add(join(home, '.npm-global', 'bin'))
    dirs.add(join(home, '.volta', 'bin'))
    dirs.add(join(home, '.pnpm'))
    try {
      const nvmDir = join(home, '.nvm', 'versions', 'node')
      const versions = readdirSync(nvmDir).sort()
      for (const ver of versions.reverse()) {
        dirs.add(join(nvmDir, ver, 'bin'))
      }
    } catch {
      // nvm not installed
    }
  }
  return [...dirs]
}

export function resolveCodexBinary(): string | null {
  const envOverride = process.env.AUTODOC_CODEX_BIN?.trim()
  if (envOverride) {
    return isExecutableFile(envOverride) ? envOverride : null
  }

  const candidateNames =
    process.platform === 'win32' ? ['codex.cmd', 'codex.exe', 'codex'] : ['codex']
  for (const dir of getAugmentedSearchDirs()) {
    for (const name of candidateNames) {
      const fullPath = join(dir, name)
      if (isExecutableFile(fullPath)) return fullPath
    }
  }
  return null
}

function buildCodexEnv(binaryPath: string): NodeJS.ProcessEnv {
  const dirs = new Set<string>([dirname(binaryPath), ...getAugmentedSearchDirs()])
  return {
    ...process.env,
    PATH: [...dirs].join(delimiter)
  }
}

export async function checkCodexCliStatus(): Promise<CodexCliStatus> {
  const binaryPath = resolveCodexBinary()
  if (!binaryPath) {
    return {
      installed: false,
      authenticated: false,
      binaryPath: null,
      version: null,
      authDetail: 'Codex CLI not found in PATH'
    }
  }

  const env = buildCodexEnv(binaryPath)
  let version: string | null = null
  try {
    const { stdout } = await execFileAsync(binaryPath, ['--version'], {
      env,
      timeout: CODEX_STATUS_TIMEOUT_MS,
      windowsHide: true
    })
    version = stdout.trim() || null
  } catch (err) {
    return {
      installed: false,
      authenticated: false,
      binaryPath,
      version: null,
      authDetail: err instanceof Error ? err.message : String(err)
    }
  }

  try {
    const { stdout, stderr } = await execFileAsync(binaryPath, ['login', 'status'], {
      env,
      timeout: CODEX_STATUS_TIMEOUT_MS,
      windowsHide: true
    })
    const combined = `${stdout}\n${stderr}`.trim()
    const notLoggedIn = /not logged in|logged out|unauthenticated|no credentials/i.test(combined)
    return {
      installed: true,
      authenticated: !notLoggedIn,
      binaryPath,
      version,
      authDetail: combined || 'Authenticated'
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    const stderrText =
      typeof err === 'object' && err !== null && 'stderr' in err
        ? String((err as { stderr?: unknown }).stderr ?? '')
        : ''
    const combined = `${message}\n${stderrText}`.trim()

    // Fallback: check ~/.codex/auth.json in case an older Codex CLI lacks `login status`
    try {
      const authJson = await readFile(join(homedir(), '.codex', 'auth.json'), 'utf8')
      const parsed = JSON.parse(authJson) as Record<string, unknown>
      const hasToken = Boolean(parsed.OPENAI_API_KEY || parsed.tokens || parsed.access_token)
      if (hasToken && !/not logged in|logged out/i.test(combined)) {
        return {
          installed: true,
          authenticated: true,
          binaryPath,
          version,
          authDetail: 'Authenticated via ~/.codex/auth.json'
        }
      }
    } catch {
      // No readable auth.json fallback
    }

    return {
      installed: true,
      authenticated: false,
      binaryPath,
      version,
      authDetail: combined || 'Not logged in. Run "codex login".'
    }
  }
}

export function stripMarkdownCodeFences(raw: string): string {
  const trimmed = raw.trim()
  const fenceMatch = trimmed.match(/^```(?:json|JSON)?\s*\n([\s\S]*?)\n```\s*$/u)
  if (fenceMatch) return fenceMatch[1].trim()
  const inlineFence = trimmed.match(/^```(?:json|JSON)?\s*([\s\S]*?)```\s*$/u)
  if (inlineFence) return inlineFence[1].trim()
  return trimmed
}

function extractDeltaFromCodexJsonEvent(line: string): string | null {
  let parsed: Record<string, unknown>
  try {
    parsed = JSON.parse(line) as Record<string, unknown>
  } catch {
    return null
  }
  const type = typeof parsed.type === 'string' ? parsed.type : ''
  if (typeof parsed.delta === 'string' && parsed.delta) {
    return parsed.delta
  }
  if (type === 'agent_message_delta' && typeof parsed.text === 'string') {
    return parsed.text
  }
  const item = parsed.item as Record<string, unknown> | undefined
  if (
    type === 'item.completed' &&
    item &&
    item.type === 'agent_message' &&
    typeof item.text === 'string'
  ) {
    return item.text
  }
  return null
}

function formatCodexFailure(code: number | null, stderr: string): Error {
  const cleanStderr = stderr.trim().slice(-500)
  if (/not logged in|login|unauthorized|401|auth|credentials|api key/i.test(cleanStderr)) {
    return new Error(
      'Codex CLI is not logged in. Run "codex login" in your terminal or switch to Ollama in Settings.'
    )
  }
  return new Error(
    `Codex CLI exited with code ${code ?? 'unknown'}${cleanStderr ? `: ${cleanStderr}` : ''}`
  )
}

export interface CodexExecOptions {
  prompt: string
  model?: string | null
  signal?: AbortSignal
  onChunk?: (delta: string) => void
  timeoutMs?: number
}

export async function runCodexExec(options: CodexExecOptions): Promise<string> {
  const binaryPath = resolveCodexBinary()
  if (!binaryPath) {
    throw new Error(
      'Codex CLI is not installed. Install @openai/codex and run "codex login", or switch to Ollama in Settings.'
    )
  }

  const outputPath = join(tmpdir(), `autodoc-codex-${randomUUID()}.txt`)
  const model = options.model?.trim()
  const streamJson = typeof options.onChunk === 'function'
  const args = [
    'exec',
    '--skip-git-repo-check',
    '--sandbox',
    'read-only',
    '--color',
    'never',
    '-o',
    outputPath,
    ...(model ? ['-m', model] : []),
    ...(streamJson ? ['--json'] : []),
    '-'
  ]

  const timeoutMs = options.timeoutMs ?? CODEX_EXEC_TIMEOUT_MS
  const env = buildCodexEnv(binaryPath)

  try {
    return await new Promise<string>((resolve, reject) => {
      if (options.signal?.aborted) {
        const reason = options.signal.reason
        reject(reason instanceof Error ? reason : new Error(String(reason ?? 'ABORTED')))
        return
      }

      const child = spawn(binaryPath, args, {
        cwd: tmpdir(),
        env,
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe']
      })

      let settled = false
      let stdout = ''
      let stderr = ''
      let jsonLineBuffer = ''
      let emittedStreamChars = 0

      const killChild = (): void => {
        if (child.killed) return
        try {
          child.kill('SIGTERM')
        } catch {
          // Ignore kill failures on already-exited processes.
        }
        const forceTimer = setTimeout(() => {
          try {
            child.kill('SIGKILL')
          } catch {
            // Ignore.
          }
        }, 2_000)
        forceTimer.unref?.()
      }

      const finish = (err: Error | null, value?: string): void => {
        if (settled) return
        settled = true
        clearTimeout(timeoutTimer)
        options.signal?.removeEventListener('abort', onAbort)
        if (err) reject(err)
        else resolve(value ?? '')
      }

      const onAbort = (): void => {
        killChild()
        const reason = options.signal?.reason
        finish(
          reason instanceof Error
            ? reason
            : new Error(typeof reason === 'string' && reason ? reason : 'ABORTED')
        )
      }

      options.signal?.addEventListener('abort', onAbort, { once: true })

      const timeoutTimer = setTimeout(() => {
        killChild()
        finish(new Error(`Codex CLI timed out after ${Math.round(timeoutMs / 1000)}s`))
      }, timeoutMs)

      child.on('error', (err) => {
        finish(new Error(`Failed to launch Codex CLI (${binaryPath}): ${err.message}`))
      })

      child.stdout.on('data', (chunk: Buffer) => {
        const text = chunk.toString('utf8')
        stdout += text
        if (!streamJson) return

        jsonLineBuffer += text
        const lines = jsonLineBuffer.split('\n')
        jsonLineBuffer = lines.pop() ?? ''
        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed) continue
          const delta = extractDeltaFromCodexJsonEvent(trimmed)
          if (delta) {
            emittedStreamChars += delta.length
            options.onChunk?.(delta)
          }
        }
      })

      child.stderr.on('data', (chunk: Buffer) => {
        stderr += chunk.toString('utf8')
      })

      child.on('close', (code) => {
        if (settled) return
        void (async () => {
          if (streamJson && jsonLineBuffer.trim()) {
            const delta = extractDeltaFromCodexJsonEvent(jsonLineBuffer.trim())
            if (delta) {
              emittedStreamChars += delta.length
              options.onChunk?.(delta)
            }
          }

          const fileText = await readFile(outputPath, 'utf8').catch(() => '')
          const finalOutput = (fileText || (!streamJson ? stdout : '')).trim()

          if (code !== 0) {
            finish(formatCodexFailure(code, stderr))
            return
          }

          if (!finalOutput && emittedStreamChars === 0) {
            finish(new Error('Codex CLI returned an empty response.'))
            return
          }

          if (streamJson && emittedStreamChars === 0 && finalOutput) {
            options.onChunk?.(finalOutput)
          }
          finish(null, finalOutput)
        })()
      })

      child.stdin.on('error', () => {
        // Handled by child close/error events.
      })
      child.stdin.end(options.prompt, 'utf8')
    })
  } finally {
    await unlink(outputPath).catch(() => {})
  }
}

export class CodexCliProvider implements LLMProvider {
  private model: string
  private activeControllers = new Set<AbortController>()
  private parserHelper: OllamaProvider

  constructor(
    model = '',
    parserHelper: OllamaProvider = new OllamaProvider('http://127.0.0.1:11434', 'codex-cli')
  ) {
    this.model = model.trim()
    this.parserHelper = parserHelper
  }

  getModel(): string {
    return this.model || 'codex-cli'
  }

  setModel(model: string): void {
    this.model = model.trim()
  }

  getGenerationContextTokens(): number {
    return CODEX_CONTEXT_TOKENS
  }

  getLastEvalTokPerSec(): number | null {
    return null
  }

  getWriterWeightedEvalTokPerSec(): number | null {
    return null
  }

  getLastWriterSkips(): WriterChunkSkip[] {
    return this.parserHelper.getLastWriterSkips()
  }

  async checkConnection(): Promise<boolean> {
    const status = await checkCodexCliStatus()
    return status.installed && status.authenticated
  }

  abortActiveRequests(reason = 'SEGMENTATION_PREEMPTED'): void {
    for (const controller of this.activeControllers) {
      controller.abort(reason)
    }
    this.activeControllers.clear()
  }

  private async runManaged(
    prompt: string,
    options?: { signal?: AbortSignal; onChunk?: (delta: string) => void }
  ): Promise<string> {
    const controller = new AbortController()
    this.activeControllers.add(controller)

    const externalSignal = options?.signal
    const onExternalAbort = (): void => {
      controller.abort(externalSignal?.reason ?? 'ABORTED')
    }
    if (externalSignal) {
      if (externalSignal.aborted) {
        onExternalAbort()
      } else {
        externalSignal.addEventListener('abort', onExternalAbort, { once: true })
      }
    }

    try {
      return await runCodexExec({
        prompt,
        model: this.model || null,
        signal: controller.signal,
        onChunk: options?.onChunk
      })
    } finally {
      externalSignal?.removeEventListener('abort', onExternalAbort)
      this.activeControllers.delete(controller)
    }
  }

  async completePrompt(
    prompt: string,
    options: {
      num_ctx: number
      num_predict: number
      temperature: number
      seed: number
      stop?: readonly string[]
      format?: unknown
    }
  ): Promise<string> {
    const expectsJson = options.format !== undefined
    const fullPrompt = expectsJson
      ? `${prompt}\n\nReturn ONLY valid JSON with no markdown code fences or extra commentary.`
      : prompt
    const raw = await this.runManaged(fullPrompt)
    return expectsJson ? stripMarkdownCodeFences(raw) : raw.trim()
  }

  async summarize(
    meetingId: string,
    transcript: string,
    onProgress?: (percent: number) => void,
    durationMinutes?: number,
    onActivity?: (activity: SegmentationActivity | null) => void
  ): Promise<MeetingSegments> {
    logAutodocEvent({
      area: 'segmentation',
      message: 'notes codex cli summarize started',
      meetingId,
      context: {
        model: this.getModel(),
        transcriptChars: transcript.length,
        durationMinutes: durationMinutes ?? null
      }
    })
    onActivity?.(null)
    return await this.parserHelper.summarizeWithCustomCaller({
      meetingId,
      transcript,
      chunkChars: CODEX_CHUNK_CHARS,
      durationMinutes,
      onProgress,
      buildChunkPrompt: ({
        chunkIndex,
        chunkCount,
        writerTranscript,
        knownTopics,
        durationMinutes: estMin
      }) => {
        const minItems = Math.max(6, Math.round(estMin * 0.6))
        const maxItems = Math.max(12, Math.min(50, Math.round(estMin * 1.3)))
        const partLine =
          chunkCount > 1
            ? `This is section ${chunkIndex + 1} of ${chunkCount} of the meeting. Extract only NEW notes from this section.`
            : `This is the complete ~${estMin}-minute meeting. Target ${minItems}-${maxItems} high-signal items total across categories (fewer for short/light meetings).`
        const topicLine =
          knownTopics.length > 0
            ? ` Reuse these existing topic labels when appropriate: ${knownTopics.join('; ')}.`
            : ''
        const userPrompt = appendMeetingLanguageDirective(
          `TRANSCRIPT:\n${writerTranscript}\n\n${partLine}${topicLine}`,
          activeMeetingLanguage()
        )
        return `${CODEX_NOTES_SYSTEM_PROMPT}\n\n${userPrompt}`
      },
      invokeChunk: async (prompt) => {
        const raw = await this.runManaged(prompt)
        return stripMarkdownCodeFences(raw)
      }
    })
  }

  async completeChat(params: {
    system?: string
    messages: Array<{ role: string; content: string }>
    signal?: AbortSignal
  }): Promise<string> {
    const prompt = formatChatMessagesForCodex(params.system, params.messages)
    const result = await this.runManaged(prompt, { signal: params.signal })
    return result.trim() || 'No response from AI.'
  }

  async streamChat(params: {
    system?: string
    messages: Array<{ role: string; content: string }>
    onChunk: (chunk: string) => void
    signal?: AbortSignal
  }): Promise<string> {
    const prompt = formatChatMessagesForCodex(params.system, params.messages)
    const result = await this.runManaged(prompt, {
      signal: params.signal,
      onChunk: params.onChunk
    })
    return result.trim()
  }
}

function formatChatMessagesForCodex(
  system: string | undefined,
  messages: Array<{ role: string; content: string }>
): string {
  const parts: string[] = []
  if (system?.trim()) {
    parts.push(`SYSTEM INSTRUCTIONS:\n${system.trim()}`)
  }
  const transcript = messages
    .map((msg) => {
      const role = msg.role.toUpperCase()
      return `${role}:\n${msg.content}`
    })
    .join('\n\n')
  if (transcript) {
    parts.push(transcript)
  }
  parts.push('ASSISTANT:')
  return parts.join('\n\n')
}

export class RoutedLlmProvider implements LLMProvider {
  constructor(
    private getAiEngine: () => AiEngine,
    private codexProvider: CodexCliProvider,
    private ollamaProvider: OllamaProvider
  ) {}

  private active(): LLMProvider {
    return this.getAiEngine() === 'codex' ? this.codexProvider : this.ollamaProvider
  }

  async summarize(
    meetingId: string,
    transcript: string,
    onProgress?: (percent: number) => void,
    durationMinutes?: number,
    onActivity?: (activity: SegmentationActivity | null) => void
  ): Promise<MeetingSegments> {
    return this.active().summarize(meetingId, transcript, onProgress, durationMinutes, onActivity)
  }

  async checkConnection(): Promise<boolean> {
    return this.active().checkConnection()
  }

  abortActiveRequests(reason?: string): void {
    this.codexProvider.abortActiveRequests(reason)
    this.ollamaProvider.abortActiveRequests(reason)
  }

  getModel(): string {
    return this.active().getModel?.() ?? 'codex-cli'
  }

  getGenerationContextTokens(): number {
    return this.active().getGenerationContextTokens?.() ?? CODEX_CONTEXT_TOKENS
  }

  setModel(model: string): void {
    this.active().setModel?.(model)
  }

  setLowMemoryMode(enabled: boolean): void {
    if (this.getAiEngine() === 'ollama') {
      this.ollamaProvider.setLowMemoryMode(enabled)
    }
  }

  setVramConstrainedContext(enabled: boolean, profile?: 'windows-vulkan' | 'windows-cpu'): void {
    if (this.getAiEngine() === 'ollama') {
      this.ollamaProvider.setVramConstrainedContext(enabled, profile)
    }
  }

  async releaseResources(meetingId?: string): Promise<boolean | void> {
    if (this.getAiEngine() === 'ollama') {
      return this.ollamaProvider.releaseResources(meetingId)
    }
    return true
  }

  getLastEvalTokPerSec(): number | null {
    return this.active().getLastEvalTokPerSec?.() ?? null
  }

  getWriterWeightedEvalTokPerSec(): number | null {
    return this.active().getWriterWeightedEvalTokPerSec?.() ?? null
  }

  getLastWriterSkips(): WriterChunkSkip[] {
    return this.active().getLastWriterSkips?.() ?? []
  }

  async completePrompt(
    prompt: string,
    options: {
      num_ctx: number
      num_predict: number
      temperature: number
      seed: number
      stop?: readonly string[]
      format?: unknown
    }
  ): Promise<string> {
    return this.active().completePrompt!(prompt, options)
  }
}
