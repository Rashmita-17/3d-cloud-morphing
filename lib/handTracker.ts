/**
 * Real-time 2D/3D hand tracking wrapper around @mediapipe/tasks-vision (HandLandmarker).
 * Two-hand interaction support:
 *  - Handedness classification (mirror-aware so user's physical Right/Left hands match screen)
 *  - Right Hand: Palm (#9) anchors & moves 3D cube; thumb-index (#4-#8) pinch scales cube
 *  - Left Hand: Open Palm (4-5 extended fingers) scatters; Closed Fist rebuilds next model
 *  - Smooth palm velocity tracking & fingertip world emitters for micro-spark trails
 */

import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

export type HandSide = "Left" | "Right";

export interface TrackedHand {
  id: number;
  /** Physical hand side from the user's perspective ("Left" or "Right") */
  handedness: HandSide;
  /** Palm center (landmark #9) normalized [0..1] in display space (mirroring applied) */
  normX: number;
  normY: number;
  /** Palm center mapped to Three.js world space on the interaction plane */
  worldX: number;
  worldY: number;
  worldZ: number;
  /** Smoothed frame-to-frame velocity in world units/sec */
  vx: number;
  vy: number;
  vz: number;
  speed: number;
  /** Normalized thumb-tip (#4) to index-tip (#8) distance relative to hand size */
  pinchRatio: number;
  /** Smoothly mapped cube scale multiplier derived from thumb-index distance */
  pinchScaleFactor: number;
  isPinching: boolean;
  /** Count of extended fingers (0..5) */
  extendedFingerCount: number;
  /** Normalized average fingertip extension relative to palm size */
  openness: number;
  /** True when 4 or 5 fingers are clearly extended */
  isOpenPalm: boolean;
  /** True when all fingertips are curled tightly toward the palm center */
  isClosedFist: boolean;
  /** True on frames with a sharp high-velocity swipe motion */
  isFastSwipe: boolean;
  /** Direction vector of current swipe velocity */
  swipeDirX: number;
  swipeDirY: number;
  /** World-space emitter points for hand velocity trails (palm + 5 fingertips) */
  emitters: { x: number; y: number; z: number }[];
}

export interface HandTrackingFrame {
  hands: TrackedHand[];
  rightHand: TrackedHand | null;
  leftHand: TrackedHand | null;
  /** Distance in world units between both hands when 2 hands are visible */
  dualHandSpread: number;
  /** True when two hands are actively spread wide apart */
  isDualHandSpread: boolean;
  /** Timestamp of frame processing (ms) */
  timestampMs: number;
}

interface HandMemory {
  worldX: number;
  worldY: number;
  worldZ: number;
  vx: number;
  vy: number;
  vz: number;
  isPinching: boolean;
  lastTimestamp: number;
}

// Match installed @mediapipe/tasks-vision version on jsDelivr CDN
const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export class HandTracker {
  private landmarker: HandLandmarker | null = null;
  private isDisposed = false;
  private lastVideoTime = -1;
  private memories: Map<number, HandMemory> = new Map();

  // Hysteresis thresholds for rock-solid gesture transitions
  private readonly pinchEnterRatio = 0.34;
  private readonly pinchExitRatio = 0.46;
  private readonly swipeSpeedThreshold = 11.5; // world units / second
  private readonly dualSpreadThreshold = 3.1; // world units between palms

  async initialize(): Promise<{ delegate: "GPU" | "CPU" }> {
    if (this.isDisposed) {
      throw new Error("HandTracker was disposed before initialization completed.");
    }

    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

    try {
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: HAND_MODEL_URL,
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.5,
      });
      return { delegate: "GPU" };
    } catch {
      // Graceful fallback to CPU delegate if WebGL/GPU delegate is unavailable
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: HAND_MODEL_URL,
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.5,
      });
      return { delegate: "CPU" };
    }
  }

  /**
   * Detect hands from the live <video> element and map them into Three.js world space.
   * Returns null if the video frame has not advanced since the last call.
   */
  detect(
    video: HTMLVideoElement,
    nowMs: number,
    mirror: boolean,
    visibleWidth: number,
    visibleHeight: number
  ): HandTrackingFrame | null {
    if (
      !this.landmarker ||
      this.isDisposed ||
      video.readyState < 2 ||
      video.videoWidth === 0
    ) {
      return null;
    }

    if (video.currentTime === this.lastVideoTime) {
      return null;
    }
    this.lastVideoTime = video.currentTime;

    const result = this.landmarker.detectForVideo(video, nowMs);
    const rawHands = result.landmarks ?? [];
    const rawHandedness = result.handedness ?? [];

    const tracked: TrackedHand[] = [];
    const matchedKeys = new Set<number>();
    const nextMemories = new Map<number, HandMemory>();

    // Account for object-cover cropping between video aspect and viewport aspect
    const videoAspect = video.videoWidth / Math.max(video.videoHeight, 1);
    const viewAspect = visibleWidth / Math.max(visibleHeight, 1);
    let scaleX = 1;
    let scaleY = 1;
    if (viewAspect > videoAspect) {
      scaleY = videoAspect / viewAspect;
    } else {
      scaleX = viewAspect / videoAspect;
    }

    for (let i = 0; i < rawHands.length; i++) {
      const lm = rawHands[i];
      if (!lm || lm.length < 21) continue;

      const wrist = lm[0];
      const thumbIp = lm[3];
      const thumbTip = lm[4];
      const indexPip = lm[6];
      const indexTip = lm[8];
      const palm = lm[9]; // Middle finger MCP — stable palm center
      const middlePip = lm[10];
      const middleTip = lm[12];
      const ringPip = lm[14];
      const ringTip = lm[16];
      const pinkyMcp = lm[17];
      const pinkyPip = lm[18];
      const pinkyTip = lm[20];

      // MediaPipe reports handedness for an unmirrored selfie frame (user's physical Right hand = "Left").
      // When mirrored for natural selfie display, invert so "Right" matches user's real Right hand.
      const mpLabel = rawHandedness[i]?.[0]?.categoryName;
      let handedness: HandSide =
        mpLabel === "Left"
          ? mirror
            ? "Right"
            : "Left"
          : mpLabel === "Right"
            ? mirror
              ? "Left"
              : "Right"
            : palm.x < 0.5
              ? mirror
                ? "Right"
                : "Left"
              : mirror
                ? "Left"
                : "Right";

      // Mirror X when webcam background is mirrored so hands align visually
      const rawNormX = mirror ? 1 - palm.x : palm.x;
      const rawNormY = palm.y;

      // Map normalized coords accounting for CSS object-cover crop
      const centeredX = (rawNormX - 0.5) / scaleX;
      const centeredY = (rawNormY - 0.5) / scaleY;
      const worldX = centeredX * visibleWidth;
      const worldY = -centeredY * visibleHeight;
      const worldZ = Math.max(-1.6, Math.min(1.6, -palm.z * 5.2));

      // Scale reference = wrist (#0) to palm (#9) distance for distance-invariant gestures
      const handScale = Math.max(
        0.04,
        Math.hypot(palm.x - wrist.x, palm.y - wrist.y, (palm.z - wrist.z) * 0.6)
      );

      // Pinch distance (#4 thumb tip to #8 index tip) normalized by hand scale
      const pinchDist = Math.hypot(
        thumbTip.x - indexTip.x,
        thumbTip.y - indexTip.y,
        (thumbTip.z - indexTip.z) * 0.65
      );
      const pinchRatio = pinchDist / handScale;

      // Smoothly map thumb-index distance to cube scale multiplier [0.48 .. 1.85]
      const pinchNorm = clamp((pinchRatio - 0.18) / (1.55 - 0.18), 0, 1);
      const pinchScaleFactor = 0.48 + pinchNorm * 1.37;

      // Accurate extended finger count (0..5) using joint distances relative to wrist / pinky MCP
      const dist2 = (a: { x: number; y: number }, b: { x: number; y: number }) =>
        Math.hypot(a.x - b.x, a.y - b.y);

      let extendedFingerCount = 0;
      if (dist2(thumbTip, pinkyMcp) > dist2(thumbIp, pinkyMcp) * 1.09) {
        extendedFingerCount++;
      }
      if (dist2(indexTip, wrist) > dist2(indexPip, wrist) * 1.12) {
        extendedFingerCount++;
      }
      if (dist2(middleTip, wrist) > dist2(middlePip, wrist) * 1.12) {
        extendedFingerCount++;
      }
      if (dist2(ringTip, wrist) > dist2(ringPip, wrist) * 1.12) {
        extendedFingerCount++;
      }
      if (dist2(pinkyTip, wrist) > dist2(pinkyPip, wrist) * 1.12) {
        extendedFingerCount++;
      }

      // Average fingertip extension from wrist normalized by hand scale
      const tips = [thumbTip, indexTip, middleTip, ringTip, pinkyTip];
      let sumExt = 0;
      for (let t = 0; t < tips.length; t++) {
        sumExt += dist2(tips[t], wrist);
      }
      const openness = sumExt / tips.length / handScale;

      // Average finger-to-palm curl ratio for reliable Closed Fist detection
      const nonThumbTips = [indexTip, middleTip, ringTip, pinkyTip];
      let sumPalmDist = 0;
      for (let t = 0; t < nonThumbTips.length; t++) {
        sumPalmDist += dist2(nonThumbTips[t], palm);
      }
      const avgTipToPalmRatio = sumPalmDist / nonThumbTips.length / handScale;

      // Match against nearest previous hand memory to avoid ID-swap velocity spikes
      let bestKey: number | null = null;
      let bestDist = 2.8;
      for (const [key, mem] of this.memories.entries()) {
        if (matchedKeys.has(key)) continue;
        if (nowMs - mem.lastTimestamp >= 320) continue;
        const d = Math.hypot(worldX - mem.worldX, worldY - mem.worldY);
        if (d < bestDist) {
          bestDist = d;
          bestKey = key;
        }
      }

      const prev = bestKey !== null ? this.memories.get(bestKey) : undefined;
      if (bestKey !== null) matchedKeys.add(bestKey);
      const id = bestKey !== null ? bestKey : i + (matchedKeys.has(i) ? 10 : 0);

      let vx = 0;
      let vy = 0;
      let vz = 0;
      let wasPinching = false;

      if (prev) {
        const dt = Math.max(0.012, Math.min(0.12, (nowMs - prev.lastTimestamp) / 1000));
        const instVx = (worldX - prev.worldX) / dt;
        const instVy = (worldY - prev.worldY) / dt;
        const instVz = (worldZ - prev.worldZ) / dt;

        // Low-pass filter for buttery smooth physics impulse & reliable swipe detection
        const smooth = 0.45;
        vx = prev.vx * (1 - smooth) + instVx * smooth;
        vy = prev.vy * (1 - smooth) + instVy * smooth;
        vz = prev.vz * (1 - smooth) + instVz * smooth;
        wasPinching = prev.isPinching;
      }

      const isPinching = wasPinching
        ? pinchRatio < this.pinchExitRatio
        : pinchRatio < this.pinchEnterRatio;

      // Left-hand gesture classification:
      // Open Palm = 4 or 5 fingers extended
      // Closed Fist = fingertips curled close to palm center (0 or 1 fingers extended)
      const isOpenPalm = extendedFingerCount >= 4;
      const isClosedFist = extendedFingerCount <= 1 && avgTipToPalmRatio < 1.04;

      const speed = Math.hypot(vx, vy);
      const isFastSwipe = speed > this.swipeSpeedThreshold;
      const swipeDirX = speed > 0.001 ? vx / speed : 0;
      const swipeDirY = speed > 0.001 ? vy / speed : 0;

      // Map palm + 5 fingertips into world coordinates for sleek velocity spark trails
      const emitterLandmarks = [palm, thumbTip, indexTip, middleTip, ringTip, pinkyTip];
      const emitters: { x: number; y: number; z: number }[] = [];
      for (let e = 0; e < emitterLandmarks.length; e++) {
        const el = emitterLandmarks[e];
        const enX = mirror ? 1 - el.x : el.x;
        const ecX = (enX - 0.5) / scaleX;
        const ecY = (el.y - 0.5) / scaleY;
        emitters.push({
          x: ecX * visibleWidth,
          y: -ecY * visibleHeight,
          z: Math.max(-1.6, Math.min(1.6, -el.z * 5.2)),
        });
      }

      nextMemories.set(id, {
        worldX,
        worldY,
        worldZ,
        vx,
        vy,
        vz,
        isPinching,
        lastTimestamp: nowMs,
      });

      tracked.push({
        id,
        handedness,
        normX: rawNormX,
        normY: rawNormY,
        worldX,
        worldY,
        worldZ,
        vx,
        vy,
        vz,
        speed,
        pinchRatio,
        pinchScaleFactor,
        isPinching,
        extendedFingerCount,
        openness,
        isOpenPalm,
        isClosedFist,
        isFastSwipe,
        swipeDirX,
        swipeDirY,
        emitters,
      });
    }

    this.memories = nextMemories;

    // Resolve rare duplicate-label edge case by screen-X position (leftmost = Left, rightmost = Right)
    let rightHand: TrackedHand | null = null;
    let leftHand: TrackedHand | null = null;

    if (tracked.length === 2 && tracked[0].handedness === tracked[1].handedness) {
      if (tracked[0].normX <= tracked[1].normX) {
        tracked[0].handedness = "Left";
        tracked[1].handedness = "Right";
      } else {
        tracked[0].handedness = "Right";
        tracked[1].handedness = "Left";
      }
    }

    for (let i = 0; i < tracked.length; i++) {
      if (tracked[i].handedness === "Right") rightHand = tracked[i];
      else leftHand = tracked[i];
    }

    let dualHandSpread = 0;
    let isDualHandSpread = false;
    if (tracked.length >= 2) {
      dualHandSpread = Math.hypot(
        tracked[0].worldX - tracked[1].worldX,
        tracked[0].worldY - tracked[1].worldY
      );
      isDualHandSpread =
        dualHandSpread > this.dualSpreadThreshold &&
        !tracked[0].isFastSwipe &&
        !tracked[1].isFastSwipe;
    }

    return {
      hands: tracked,
      rightHand,
      leftHand,
      dualHandSpread,
      isDualHandSpread,
      timestampMs: nowMs,
    };
  }

  dispose(): void {
    this.isDisposed = true;
    this.memories.clear();
    if (this.landmarker) {
      this.landmarker.close();
      this.landmarker = null;
    }
  }
}
