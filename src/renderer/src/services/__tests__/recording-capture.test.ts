import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { captureRecordingRecoveryFailure, recordPersistentDiagnosticAction } = vi.hoisted(() => ({
  captureRecordingRecoveryFailure: vi.fn(),
  recordPersistentDiagnosticAction: vi.fn()
}))

vi.mock('../renderer-sentry', () => ({
  captureRecordingRecoveryFailure
}))

vi.mock('../diagnostic-trail', () => ({
  recordPersistentDiagnosticAction
}))

class MockTrack extends EventTarget {
  kind: 'audio' | 'video'
  readyState: 'live' | 'ended' = 'live'

  constructor(kind: 'audio' | 'video') {
    super()
    this.kind = kind
  }

  stop(): void {
    if (this.readyState === 'ended') return
    this.readyState = 'ended'
    this.dispatchEvent(new Event('ended'))
  }
}

class MockMediaStream {
  private readonly tracks: MockTrack[]
  readonly signalLevel: number

  constructor(tracks: MockTrack[] = [], options?: { signalLevel?: number }) {
    this.tracks = tracks
    this.signalLevel = options?.signalLevel ?? 0
  }

  getTracks(): MockTrack[] {
    return [...this.tracks]
  }

  getAudioTracks(): MockTrack[] {
    return this.tracks.filter((track) => track.kind === 'audio')
  }

  getVideoTracks(): MockTrack[] {
    return this.tracks.filter((track) => track.kind === 'video')
  }
}

class MockMediaRecorder extends EventTarget {
  static isTypeSupported(_mimeType: string): boolean {
    return true
  }

  state: 'inactive' | 'recording' = 'inactive'
  mimeType: string
  ondataavailable: ((event: { data: Blob }) => void) | null = null

  constructor(_stream: MockMediaStream, options?: MediaRecorderOptions) {
    super()
    this.mimeType = options?.mimeType ?? 'video/webm'
  }

  start(): void {
    this.state = 'recording'
  }

  requestData(): void {
    // No-op for test coverage.
  }

  stop(): void {
    this.state = 'inactive'
    this.dispatchEvent(new Event('stop'))
  }
}

class MockAnalyser {
  fftSize = 2048
  smoothingTimeConstant = 0.2
  readonly frequencyBinCount = 32
  stream: MockMediaStream | null = null

  getByteFrequencyData(data: Uint8Array): void {
    data.fill(this.stream?.signalLevel ?? 0)
  }
}

class MockAudioContext {
  createMediaStreamSource(stream: MockMediaStream): { connect: (analyser: MockAnalyser) => void } {
    return {
      connect: (analyser: MockAnalyser) => {
        analyser.stream = stream
      }
    }
  }

  createAnalyser(): MockAnalyser {
    return new MockAnalyser()
  }

  resume(): Promise<void> {
    return Promise.resolve()
  }

  close(): Promise<void> {
    return Promise.resolve()
  }
}

function segmentTimingCalls(): Array<{
  type: 'mic' | 'system'
  segmentIndex: number
  offsetMs: number
}> {
  return vi
    .mocked(window.electronAPI.invoke)
    .mock.calls.filter(([channel]) => channel === 'recording:save-segment-timing')
    .map(([, , type, segmentIndex, offsetMs]) => ({
      type: type as 'mic' | 'system',
      segmentIndex: segmentIndex as number,
      offsetMs: offsetMs as number
    }))
}

function createMockStreamForConstraints(
  constraints: MediaStreamConstraints | undefined
): MockMediaStream {
  if (constraints?.audio === false) {
    return new MockMediaStream([new MockTrack('video')])
  }

  if (constraints?.audio && constraints?.video) {
    return new MockMediaStream([new MockTrack('audio'), new MockTrack('video')], {
      signalLevel: 12
    })
  }

  return new MockMediaStream([new MockTrack('audio')], { signalLevel: 12 })
}

describe('recording-capture', () => {
  let deviceChangeListeners: Array<() => void> = []
  let recoveryReject: ((reason?: unknown) => void) | null = null
  let consoleWarnSpy: ReturnType<typeof vi.spyOn>
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>
  let getUserMediaMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    vi.useFakeTimers()
    vi.resetModules()

    deviceChangeListeners = []
    recoveryReject = null

    getUserMediaMock = vi.fn((constraints: MediaStreamConstraints) =>
      Promise.resolve(createMockStreamForConstraints(constraints))
    )

    const mediaDevices = {
      getUserMedia: getUserMediaMock,
      enumerateDevices: vi.fn().mockResolvedValue([
        { kind: 'audioinput', deviceId: 'default', groupId: 'mic-default', label: 'Mic' },
        { kind: 'audiooutput', deviceId: 'default', groupId: 'speaker-default', label: 'Speaker' }
      ]),
      addEventListener: vi.fn((_event: string, listener: () => void) => {
        deviceChangeListeners.push(listener)
      }),
      removeEventListener: vi.fn((_event: string, listener: () => void) => {
        deviceChangeListeners = deviceChangeListeners.filter((entry) => entry !== listener)
      })
    }

    vi.stubGlobal('navigator', { mediaDevices })
    vi.stubGlobal('MediaStream', MockMediaStream)
    vi.stubGlobal('MediaRecorder', MockMediaRecorder)
    vi.stubGlobal('AudioContext', MockAudioContext)
    Object.defineProperty(window, 'electronAPI', {
      configurable: true,
      value: {
        send: vi.fn(),
        invoke: vi.fn().mockResolvedValue({ status: 'written' }),
        on: vi.fn(() => vi.fn())
      }
    })

    consoleWarnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
    consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
    consoleWarnSpy.mockRestore()
    consoleErrorSpy.mockRestore()
    vi.clearAllMocks()
  })

  it('fails to start when neither system audio nor microphone has a live audio track', async () => {
    const { startCapture } = await import('../recording-capture')
    const { useToastStore } = await import('../../stores/toast')
    useToastStore.setState({ activeToast: null })
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) =>
      constraints.audio && constraints.video
        ? Promise.resolve(new MockMediaStream([new MockTrack('video')]))
        : Promise.reject(new DOMException('Denied', 'NotAllowedError'))
    )
    await expect(startCapture('window:1', 'meeting-1')).rejects.toThrow(
      'No audio capture streams are live.'
    )
    expect(useToastStore.getState().activeToast).toMatchObject({
      messageKey: 'recording.microphoneRevoked',
      action: { labelKey: 'upcoming.openSettings' }
    })
  })

  it('does not start a video recorder or record video chunks/timings', async () => {
    const recorderMimeTypes: string[] = []
    class TrackingMediaRecorder extends MockMediaRecorder {
      constructor(stream: MockMediaStream, options?: MediaRecorderOptions) {
        super(stream, options)
        recorderMimeTypes.push(options?.mimeType ?? '')
      }
    }
    vi.stubGlobal('MediaRecorder', TrackingMediaRecorder)

    const { startCapture, stopCapture } = await import('../recording-capture')
    await startCapture('window:1', 'meeting-audio-only')

    expect(getUserMediaMock).toHaveBeenCalledTimes(2)
    expect(recorderMimeTypes).toEqual(['audio/webm;codecs=opus', 'audio/webm;codecs=opus'])
    expect(segmentTimingCalls()).toEqual([
      { type: 'mic', segmentIndex: 0, offsetMs: 0 },
      { type: 'system', segmentIndex: 0, offsetMs: 0 }
    ])

    await stopCapture()
  })

  it('keeps a translation key when system audio is unavailable', async () => {
    const { startCapture, stopCapture } = await import('../recording-capture')
    const { useToastStore } = await import('../../stores/toast')
    useToastStore.setState({ activeToast: null })
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) =>
      Promise.resolve(
        constraints.audio && constraints.video
          ? new MockMediaStream([new MockTrack('video')])
          : createMockStreamForConstraints(constraints)
      )
    )
    await startCapture('window:1', 'meeting-1')
    expect(useToastStore.getState().activeToast).toMatchObject({
      messageKey: 'recording.systemAudioCaptureFailed'
    })
    await stopCapture()
  })

  it('keeps a translation key when the microphone cannot start', async () => {
    const { startCapture, stopCapture } = await import('../recording-capture')
    const { useToastStore } = await import('../../stores/toast')
    useToastStore.setState({ activeToast: null })
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) =>
      constraints.audio && !constraints.video
        ? Promise.reject(new DOMException('Denied', 'NotAllowedError'))
        : Promise.resolve(createMockStreamForConstraints(constraints))
    )
    await startCapture('window:1', 'meeting-1')
    expect(useToastStore.getState().activeToast).toMatchObject({
      messageKey: 'recording.microphoneRevoked',
      action: { labelKey: 'upcoming.openSettings' }
    })
    await stopCapture()
  })

  it('does not show a recovery failure toast when stopping during capture recovery', async () => {
    const { startCapture, stopCapture } = await import('../recording-capture')
    const { useToastStore } = await import('../../stores/toast')

    useToastStore.setState({ activeToast: null })

    let getUserMediaCallCount = 0
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1
      if (getUserMediaCallCount === 3) {
        return new Promise<MockMediaStream>((_, reject) => {
          recoveryReject = reject
        })
      }
      return Promise.resolve(createMockStreamForConstraints(constraints))
    })

    await startCapture('window:1', 'meeting-1')

    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()

    const stopPromise = stopCapture()

    recoveryReject?.(new Error('meeting already ended'))
    await Promise.resolve()
    await stopPromise

    expect(useToastStore.getState().activeToast).toBeNull()
  })

  it('does not show a recovery failure toast when recovery fails', async () => {
    const { startCapture } = await import('../recording-capture')
    const { useToastStore } = await import('../../stores/toast')

    useToastStore.setState({ activeToast: null })

    let getUserMediaCallCount = 0
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1
      if (getUserMediaCallCount === 3) {
        return new Promise<MockMediaStream>((_, reject) => {
          recoveryReject = reject
        })
      }
      return Promise.resolve(createMockStreamForConstraints(constraints))
    })

    await startCapture('window:1', 'meeting-1')

    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()
    recoveryReject?.(new Error('route switch failed'))
    await Promise.resolve()

    expect(useToastStore.getState().activeToast).toBeNull()
  })

  it('does not show permission toasts during audio capture recovery', async () => {
    const { startCapture, stopCapture } = await import('../recording-capture')
    const { useToastStore } = await import('../../stores/toast')
    const showToastSpy = vi.spyOn(useToastStore.getState(), 'showToast')

    useToastStore.setState({ activeToast: null })

    let initialMicTrack: MockTrack | null = null

    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      const stream = createMockStreamForConstraints(constraints)
      if (!(constraints.audio && constraints.video)) {
        initialMicTrack = stream.getAudioTracks()[0] ?? null
      }
      return Promise.resolve(stream)
    })

    await startCapture('window:1', 'meeting-1')
    showToastSpy.mockClear()

    initialMicTrack?.stop()

    await vi.advanceTimersByTimeAsync(15_000)
    await Promise.resolve()

    expect(showToastSpy).not.toHaveBeenCalled()
    expect(recordPersistentDiagnosticAction).not.toHaveBeenCalledWith(
      expect.objectContaining({
        action: 'microphone_capture_failed'
      })
    )
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered',
        details: expect.objectContaining({
          reason: 'mic:ended'
        })
      })
    )

    await stopCapture()
  }, 20_000)

  it('captures a terminal recovery failure after the final retry when recorder creation fails', async () => {
    let currentMicTrack: MockTrack | null = null
    let getUserMediaCallCount = 0

    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1
      const stream = createMockStreamForConstraints(constraints)
      if (getUserMediaCallCount <= 2 && !(constraints.audio && constraints.video)) {
        currentMicTrack = stream.getAudioTracks()[0] ?? null
      }
      return Promise.resolve(stream)
    })

    let failMicRecorder = false
    vi.stubGlobal(
      'MediaRecorder',
      class extends MockMediaRecorder {
        override start(): void {
          if (failMicRecorder) {
            throw new Error('route switch failed')
          }
          super.start()
        }
      }
    )

    const { isCapturing, startCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')
    failMicRecorder = true

    currentMicTrack?.stop()

    await vi.advanceTimersByTimeAsync(20_000)
    await Promise.resolve()

    expect(captureRecordingRecoveryFailure).toHaveBeenCalledTimes(1)
    expect(captureRecordingRecoveryFailure).toHaveBeenCalledWith(
      expect.any(Error),
      expect.objectContaining({
        meetingId: 'meeting-1',
        sourceType: 'window',
        attemptCount: 4,
        failureKind: 'failed'
      })
    )
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_failed'
      })
    )
    expect(isCapturing()).toBe(false)
  })

  it('retries capture recovery after a transient microphone failure', async () => {
    let currentMicTrack: MockTrack | null = null
    let getUserMediaCallCount = 0
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1
      if (getUserMediaCallCount <= 2) {
        const stream = createMockStreamForConstraints(constraints)
        if (!(constraints.audio && constraints.video)) {
          currentMicTrack = stream.getAudioTracks()[0] ?? null
        }
        return Promise.resolve(stream)
      }
      if (getUserMediaCallCount === 3) {
        return Promise.reject(new Error('device route still switching'))
      }
      return Promise.resolve(createMockStreamForConstraints(constraints))
    })

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    currentMicTrack?.stop()

    await vi.advanceTimersByTimeAsync(2_250)
    await Promise.resolve()

    expect(getUserMediaMock).toHaveBeenCalledTimes(4)
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_waiting_for_routes',
        details: expect.objectContaining({
          attempt: 1,
          reason: 'mic:ended',
          missingSources: ['mic']
        })
      })
    )
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })

  it('retries recovery until the microphone stream returns after a route change', async () => {
    let currentMicGroupId = 'mic-default'

    const mediaDevices = navigator.mediaDevices as MediaDevices & {
      enumerateDevices: ReturnType<typeof vi.fn>
    }
    mediaDevices.enumerateDevices = vi.fn().mockImplementation(async () => [
      {
        kind: 'audioinput',
        deviceId: 'default',
        groupId: currentMicGroupId,
        label: `Mic ${currentMicGroupId}`
      },
      {
        kind: 'audiooutput',
        deviceId: 'default',
        groupId: 'speaker-default',
        label: 'Speaker'
      }
    ])

    let getUserMediaCallCount = 0
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1

      if (getUserMediaCallCount <= 2) {
        return Promise.resolve(createMockStreamForConstraints(constraints))
      }

      if (getUserMediaCallCount === 3) {
        return Promise.resolve(new MockMediaStream())
      }

      return Promise.resolve(createMockStreamForConstraints(constraints))
    })

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    currentMicGroupId = 'mic-switched'
    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(2_250)
    await Promise.resolve()

    expect(getUserMediaMock.mock.calls.length).toBeGreaterThan(2)
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered',
        details: expect.objectContaining({
          reason: 'devicechange',
          segmentIndex: 1
        })
      })
    )
    expect(isCapturing()).toBe(true)

    await stopCapture()
  }, 15_000)

  it('recovers an ended mic track without restarting system audio capture', async () => {
    let initialMicStream: MockMediaStream | null = null

    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      const stream = createMockStreamForConstraints(constraints)
      if (!(constraints.audio === false) && !(constraints.audio && constraints.video)) {
        initialMicStream = stream
      }
      return Promise.resolve(stream)
    })

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    initialMicStream?.getAudioTracks()[0]?.stop()

    await vi.advanceTimersByTimeAsync(2_250)
    await Promise.resolve()

    expect(getUserMediaMock).toHaveBeenCalledTimes(3)
    expect(getUserMediaMock.mock.calls[2]?.[0]).toEqual({
      audio: { echoCancellation: true, noiseSuppression: true }
    })
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_started',
        details: expect.objectContaining({
          reason: 'mic:ended',
          expectedAudio: {
            hasMic: true,
            hasSystemAudio: true
          }
        })
      })
    )
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered',
        details: expect.objectContaining({
          reason: 'mic:ended',
          segmentIndex: 1,
          expectedAudio: {
            hasMic: true,
            hasSystemAudio: true
          },
          actualAudio: {
            hasMic: true,
            hasSystemAudio: true
          }
        })
      })
    )
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })

  it('recovers only microphone capture for input and output route changes', async () => {
    let currentMicGroupId = 'mic-default'
    let currentSpeakerGroupId = 'speaker-default'

    const mediaDevices = navigator.mediaDevices as MediaDevices & {
      enumerateDevices: ReturnType<typeof vi.fn>
    }
    mediaDevices.enumerateDevices = vi.fn().mockImplementation(async () => [
      {
        kind: 'audioinput',
        deviceId: 'default',
        groupId: currentMicGroupId,
        label: `Mic ${currentMicGroupId}`
      },
      {
        kind: 'audiooutput',
        deviceId: 'default',
        groupId: currentSpeakerGroupId,
        label: `Speaker ${currentSpeakerGroupId}`
      }
    ])

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    currentMicGroupId = 'mic-switched'
    currentSpeakerGroupId = 'speaker-switched'
    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()

    expect(getUserMediaMock).toHaveBeenCalledTimes(3)
    expect(getUserMediaMock.mock.calls[2]?.[0]).toEqual({
      audio: { echoCancellation: true, noiseSuppression: true }
    })
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_started',
        details: expect.objectContaining({
          reason: 'devicechange',
          audioOnly: true,
          plannedSources: ['mic']
        })
      })
    )
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered',
        details: expect.objectContaining({
          reason: 'devicechange',
          segmentIndex: 1,
          actualAudio: {
            hasMic: true,
            hasSystemAudio: true
          }
        })
      })
    )
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })

  it('recovers microphone capture for an output-only route change', async () => {
    let currentSpeakerGroupId = 'speaker-default'

    const mediaDevices = navigator.mediaDevices as MediaDevices & {
      enumerateDevices: ReturnType<typeof vi.fn>
    }
    mediaDevices.enumerateDevices = vi.fn().mockImplementation(async () => [
      {
        kind: 'audioinput',
        deviceId: 'default',
        groupId: 'mic-default',
        label: 'Mic'
      },
      {
        kind: 'audiooutput',
        deviceId: 'default',
        groupId: currentSpeakerGroupId,
        label: `Speaker ${currentSpeakerGroupId}`
      }
    ])

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    currentSpeakerGroupId = 'speaker-switched'
    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()

    expect(getUserMediaMock).toHaveBeenCalledTimes(3)
    expect(getUserMediaMock.mock.calls[2]?.[0]).toEqual({
      audio: { echoCancellation: true, noiseSuppression: true }
    })
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_started',
        details: expect.objectContaining({
          reason: 'devicechange',
          audioOnly: true,
          plannedSources: ['mic']
        })
      })
    )
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered',
        details: expect.objectContaining({
          reason: 'devicechange',
          segmentIndex: 1
        })
      })
    )
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })

  it('reports degraded recovery when expected audio never returns', async () => {
    let currentMicGroupId = 'mic-default'

    const mediaDevices = navigator.mediaDevices as MediaDevices & {
      enumerateDevices: ReturnType<typeof vi.fn>
    }
    mediaDevices.enumerateDevices = vi.fn().mockImplementation(async () => [
      {
        kind: 'audioinput',
        deviceId: 'default',
        groupId: currentMicGroupId,
        label: `Mic ${currentMicGroupId}`
      },
      {
        kind: 'audiooutput',
        deviceId: 'default',
        groupId: 'speaker-default',
        label: 'Speaker'
      }
    ])

    let getUserMediaCallCount = 0
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1

      if (getUserMediaCallCount <= 2) {
        return Promise.resolve(createMockStreamForConstraints(constraints))
      }

      return Promise.resolve(new MockMediaStream())
    })

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    currentMicGroupId = 'mic-switched'
    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(9_750)
    await Promise.resolve()

    expect(captureRecordingRecoveryFailure).toHaveBeenCalledWith(
      expect.objectContaining({
        message: 'Capture recovery completed with missing audio sources: mic'
      }),
      expect.objectContaining({
        meetingId: 'meeting-1',
        sourceType: 'window',
        attemptCount: 4,
        missingSources: ['mic'],
        failureKind: 'degraded'
      })
    )
    expect(recordPersistentDiagnosticAction).toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered_degraded'
      })
    )
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })

  it('does not treat a silent replacement microphone as fully recovered after devicechange', async () => {
    let currentMicGroupId = 'mic-default'

    const mediaDevices = navigator.mediaDevices as MediaDevices & {
      enumerateDevices: ReturnType<typeof vi.fn>
    }
    mediaDevices.enumerateDevices = vi.fn().mockImplementation(async () => [
      {
        kind: 'audioinput',
        deviceId: 'default',
        groupId: currentMicGroupId,
        label: `Mic ${currentMicGroupId}`
      },
      {
        kind: 'audiooutput',
        deviceId: 'default',
        groupId: 'speaker-default',
        label: 'Speaker'
      }
    ])

    let getUserMediaCallCount = 0
    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1

      if (getUserMediaCallCount <= 2) {
        return Promise.resolve(createMockStreamForConstraints(constraints))
      }

      if (constraints.audio && constraints.video) {
        return Promise.resolve(
          new MockMediaStream([new MockTrack('audio'), new MockTrack('video')], {
            signalLevel: 12
          })
        )
      }

      return Promise.resolve(new MockMediaStream([new MockTrack('audio')], { signalLevel: 0 }))
    })

    const { startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')

    currentMicGroupId = 'mic-switched'
    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()

    expect(recordPersistentDiagnosticAction).not.toHaveBeenCalledWith(
      expect.objectContaining({
        category: 'recording',
        action: 'capture_recovery_recovered'
      })
    )

    await stopCapture()
  })

  it('still throws when capture start is requested while another capture is active', async () => {
    const { startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-1')
    await expect(startCapture('window:2', 'meeting-2')).rejects.toThrow('Capture already active')

    await stopCapture()
  })

  it('does not burn segment indices on failed audio recovery attempts', async () => {
    let currentMicTrack: MockTrack | null = null
    let recoveryPhase: 'idle' | 'recovering' = 'idle'
    let recoveryMicAttempt = 0
    let getUserMediaCallCount = 0

    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1

      if (getUserMediaCallCount <= 2) {
        const stream = createMockStreamForConstraints(constraints)
        if (!(constraints.audio && constraints.video)) {
          currentMicTrack = stream.getAudioTracks()[0] ?? null
        }
        return Promise.resolve(stream)
      }

      if (!(constraints.audio && constraints.video) && recoveryPhase === 'recovering') {
        recoveryMicAttempt += 1
        if (recoveryMicAttempt <= 3) {
          return Promise.reject(new Error('AbortError: Timeout starting mic source'))
        }

        recoveryPhase = 'idle'
        recoveryMicAttempt = 0
        const stream = new MockMediaStream([new MockTrack('audio')], { signalLevel: 12 })
        currentMicTrack = stream.getAudioTracks()[0] ?? null
        return Promise.resolve(stream)
      }

      return Promise.resolve(createMockStreamForConstraints(constraints))
    })

    const { startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-indices', 'Zoom Meeting')

    recoveryPhase = 'recovering'
    recoveryMicAttempt = 0
    currentMicTrack?.stop()

    await vi.advanceTimersByTimeAsync(15_000)
    await Promise.resolve()

    expect(
      recordPersistentDiagnosticAction.mock.calls.some(
        ([payload]) =>
          payload.action === 'capture_recovery_recovered' && payload.details?.segmentIndex === 1
      )
    ).toBe(true)
    expect(
      recordPersistentDiagnosticAction.mock.calls.some(
        ([payload]) =>
          payload.action === 'capture_recovery_recovered' &&
          typeof payload.details?.segmentIndex === 'number' &&
          payload.details.segmentIndex > 1
      )
    ).toBe(false)

    await stopCapture()
  }, 30_000)

  it('keeps system audio running while mic recovery retries', async () => {
    let currentMicTrack: MockTrack | null = null
    let recoveryPhase: 'idle' | 'recovering' = 'idle'
    let recoveryMicAttempt = 0
    let getUserMediaCallCount = 0

    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      getUserMediaCallCount += 1

      if (getUserMediaCallCount <= 2) {
        const stream = createMockStreamForConstraints(constraints)
        if (!(constraints.audio && constraints.video)) {
          currentMicTrack = stream.getAudioTracks()[0] ?? null
        }
        return Promise.resolve(stream)
      }

      if (!(constraints.audio && constraints.video) && recoveryPhase === 'recovering') {
        recoveryMicAttempt += 1
        if (recoveryMicAttempt <= 3) {
          return Promise.reject(new Error('AbortError: Timeout starting mic source'))
        }

        recoveryPhase = 'idle'
        const stream = new MockMediaStream([new MockTrack('audio')], { signalLevel: 12 })
        currentMicTrack = stream.getAudioTracks()[0] ?? null
        return Promise.resolve(stream)
      }

      return Promise.resolve(createMockStreamForConstraints(constraints))
    })

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-audio-keep', 'Slack')
    const systemCallsAfterStart = getUserMediaMock.mock.calls.filter(([{ audio, video }]) =>
      Boolean(audio && video)
    ).length
    expect(segmentTimingCalls()).toEqual([
      { type: 'mic', segmentIndex: 0, offsetMs: 0 },
      { type: 'system', segmentIndex: 0, offsetMs: 0 }
    ])

    recoveryPhase = 'recovering'
    currentMicTrack?.stop()
    await vi.advanceTimersByTimeAsync(15_000)
    await Promise.resolve()

    const systemCallsAfterRecovery = getUserMediaMock.mock.calls.filter(([{ audio, video }]) =>
      Boolean(audio && video)
    ).length
    expect(systemCallsAfterRecovery).toBe(systemCallsAfterStart)
    expect(segmentTimingCalls()).toEqual([
      { type: 'mic', segmentIndex: 0, offsetMs: 0 },
      { type: 'system', segmentIndex: 0, offsetMs: 0 },
      { type: 'mic', segmentIndex: 1, offsetMs: expect.any(Number) }
    ])
    expect(isCapturing()).toBe(true)

    await stopCapture()
  }, 30_000)

  it('anchors later audio recovery offsets to the original meeting start', async () => {
    let currentMicGroupId = 'mic-default'

    const mediaDevices = navigator.mediaDevices as MediaDevices & {
      enumerateDevices: ReturnType<typeof vi.fn>
    }
    mediaDevices.enumerateDevices = vi.fn().mockImplementation(async () => [
      {
        kind: 'audioinput',
        deviceId: 'default',
        groupId: currentMicGroupId,
        label: `Mic ${currentMicGroupId}`
      },
      {
        kind: 'audiooutput',
        deviceId: 'default',
        groupId: 'speaker-default',
        label: 'Speaker'
      }
    ])

    const { startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-origin', 'Slack')
    await vi.advanceTimersByTimeAsync(65_000)

    currentMicGroupId = 'mic-switched'
    deviceChangeListeners.forEach((listener) => listener())
    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()

    const replacementMic = segmentTimingCalls().find(
      (entry) => entry.type === 'mic' && entry.segmentIndex > 0
    )
    expect(replacementMic?.offsetMs).toBeGreaterThanOrEqual(65_000)
    expect(
      segmentTimingCalls().filter((entry) => entry.type === 'system' && entry.segmentIndex > 0)
    ).toEqual([])

    await stopCapture()
  }, 30_000)

  it('continues with system audio and reports degraded when mic never returns', async () => {
    let currentMicTrack: MockTrack | null = null

    getUserMediaMock.mockImplementation((constraints: MediaStreamConstraints) => {
      const stream = createMockStreamForConstraints(constraints)
      if (!(constraints.audio && constraints.video)) {
        if (getUserMediaMock.mock.calls.length > 2) {
          return Promise.reject(new Error('NotReadableError: Could not start audio source'))
        }
        currentMicTrack = stream.getAudioTracks()[0] ?? null
        return Promise.resolve(stream)
      }

      return Promise.resolve(stream)
    })

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-degraded-mic', 'Zoom Meeting')
    currentMicTrack?.stop()
    await vi.advanceTimersByTimeAsync(20_000)
    await Promise.resolve()

    expect(captureRecordingRecoveryFailure).toHaveBeenCalledTimes(1)
    expect(captureRecordingRecoveryFailure).toHaveBeenCalledWith(
      expect.objectContaining({
        message: 'Capture recovery completed with missing audio sources: mic'
      }),
      expect.objectContaining({
        meetingId: 'meeting-degraded-mic',
        failureKind: 'degraded',
        attemptCount: 4,
        missingSources: ['mic']
      })
    )
    expect(isCapturing()).toBe(true)
    await stopCapture()
  }, 30_000)

  it('skips full recovery for devicechange when audio routes are unchanged', async () => {
    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await startCapture('window:1', 'meeting-devicechange', 'Zoom Meeting')
    const callsAfterStart = getUserMediaMock.mock.calls.length

    deviceChangeListeners.forEach((listener) => listener())

    await vi.advanceTimersByTimeAsync(750)
    await Promise.resolve()

    expect(getUserMediaMock.mock.calls.length).toBe(callsAfterStart)
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })

  describe('when a recording chunk cannot be saved', () => {
    const chunk = { size: 4, arrayBuffer: async () => new ArrayBuffer(4) } as Blob
    let recorders: MockMediaRecorder[]

    function answerChunksWith(answer: () => Promise<unknown>): void {
      vi.mocked(window.electronAPI.invoke).mockImplementation(((channel: string) =>
        channel === 'recording:save-chunk' ? answer() : Promise.resolve(undefined)) as never)
    }

    async function startWithStopHandler(meetingId = 'meeting-save') {
      const capture = await import('../recording-capture')
      const { useToastStore } = await import('../../stores/toast')
      useToastStore.setState({ activeToast: null })
      const onUnrecoverable = vi.fn().mockResolvedValue(undefined)
      capture.setUnrecoverableCaptureHandler(onUnrecoverable)
      await capture.startCapture('window:1', meetingId, 'Zoom Meeting')
      return { ...capture, useToastStore, onUnrecoverable }
    }

    function emitChunkFromEveryTrack(): void {
      for (const recorder of recorders) recorder.ondataavailable?.({ data: chunk })
    }

    beforeEach(() => {
      recorders = []
      vi.stubGlobal(
        'MediaRecorder',
        class extends MockMediaRecorder {
          constructor(stream: MockMediaStream, options?: MediaRecorderOptions) {
            super(stream, options)
            recorders.push(this)
          }
        }
      )
    })

    it('stops capture and notifies once when every track fails together', async () => {
      answerChunksWith(() => Promise.resolve({ status: 'failed', code: 'ENOENT' }))
      const { isCapturing, useToastStore, onUnrecoverable } = await startWithStopHandler()
      expect(recorders.length).toBeGreaterThan(1)

      emitChunkFromEveryTrack()
      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)

      expect(isCapturing()).toBe(false)
      expect(onUnrecoverable).toHaveBeenCalledTimes(1)
      expect(useToastStore.getState().activeToast).toMatchObject({
        type: 'warning',
        messageKey: 'recording.saveFailedStopped'
      })
    })

    it('treats an unexpected rejection like a failed write', async () => {
      answerChunksWith(() => Promise.reject(new Error('IPC failed')))
      const { isCapturing, onUnrecoverable } = await startWithStopHandler()

      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)

      expect(isCapturing()).toBe(false)
      expect(onUnrecoverable).toHaveBeenCalledTimes(1)
    })

    it('remembers a failed save once, for the code that records the outcome', async () => {
      answerChunksWith(() => Promise.resolve({ status: 'failed', code: 'ENOENT' }))
      const { takeChunkSaveFailure } = await startWithStopHandler()
      expect(takeChunkSaveFailure()).toBe(false)

      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)

      expect(takeChunkSaveFailure()).toBe(true)
      expect(takeChunkSaveFailure()).toBe(false)
    })

    it('does not carry a failed save into the next recording', async () => {
      answerChunksWith(() => Promise.resolve({ status: 'failed', code: 'ENOENT' }))
      const { startCapture, stopCapture, takeChunkSaveFailure } =
        await startWithStopHandler('meeting-first')
      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)

      answerChunksWith(() => Promise.resolve({ status: 'written' }))
      await startCapture('window:1', 'meeting-second', 'Zoom Meeting')

      expect(takeChunkSaveFailure()).toBe(false)
      await stopCapture()
    })

    it('keeps recording when chunks are written or ignored', async () => {
      const answers = [{ status: 'written' }, { status: 'ignored' }]
      answerChunksWith(() => Promise.resolve(answers.shift() ?? { status: 'written' }))
      const { isCapturing, stopCapture, useToastStore, onUnrecoverable } =
        await startWithStopHandler()

      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)

      expect(isCapturing()).toBe(true)
      expect(onUnrecoverable).not.toHaveBeenCalled()
      expect(useToastStore.getState().activeToast).toBeNull()
      await stopCapture()
    })

    it('notifies without a second stop when the last chunks fail during a normal stop', async () => {
      answerChunksWith(() => Promise.resolve({ status: 'failed', code: 'ENOSPC' }))
      const { stopCapture, useToastStore, onUnrecoverable } = await startWithStopHandler()

      const stopping = stopCapture()
      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)
      await stopping

      expect(onUnrecoverable).not.toHaveBeenCalled()
      expect(useToastStore.getState().activeToast).toMatchObject({
        messageKey: 'recording.saveFailedStopped'
      })
    })

    it('handles a failure in a later recording after an earlier one failed', async () => {
      answerChunksWith(() => Promise.resolve({ status: 'failed', code: 'ENOENT' }))
      const { startCapture, isCapturing, onUnrecoverable } =
        await startWithStopHandler('meeting-first')
      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)
      expect(onUnrecoverable).toHaveBeenCalledTimes(1)

      recorders = []
      await startCapture('window:1', 'meeting-second', 'Zoom Meeting')
      emitChunkFromEveryTrack()
      await vi.advanceTimersByTimeAsync(6_000)

      expect(isCapturing()).toBe(false)
      expect(onUnrecoverable).toHaveBeenCalledTimes(2)
    })
  })

  it('falls back to the next recorder MIME option when MediaRecorder.start throws', async () => {
    const recorderMimeTypes: string[] = []

    class StartFailMediaRecorder extends MockMediaRecorder {
      static override isTypeSupported(_mimeType: string): boolean {
        return true
      }

      constructor(stream: MockMediaStream, options?: MediaRecorderOptions) {
        super(stream, options)
        recorderMimeTypes.push(options?.mimeType ?? '')
      }

      override start(): void {
        if (this.mimeType === 'audio/webm;codecs=opus') {
          throw new Error('encoder unavailable')
        }
        super.start()
      }
    }

    vi.stubGlobal('MediaRecorder', StartFailMediaRecorder)

    const { isCapturing, startCapture, stopCapture } = await import('../recording-capture')

    await expect(startCapture('window:1', 'meeting-1')).resolves.toBeUndefined()
    expect(recorderMimeTypes.filter((mimeType) => mimeType.startsWith('audio/'))).toEqual([
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/webm;codecs=opus',
      'audio/webm'
    ])
    expect(isCapturing()).toBe(true)

    await stopCapture()
  })
})
