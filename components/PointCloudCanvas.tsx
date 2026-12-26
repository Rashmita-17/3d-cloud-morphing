"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import {
  Camera,
  CameraOff,
  EyeOff,
  MousePointer2,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { HandTracker, TrackedHand } from "@/lib/handTracker";
import { generateBlueCloud } from "@/lib/lilyGeometry";
import {
  generateProceduralShape,
  loadCustomModelFromFile,
  loadOptionalCustomModel,
  NormalizedShapeData,
  SHAPE_LIST,
  SHAPE_META_MAP,
  ShapeId,
} from "@/lib/morphShapes";
import {
  ambientFragmentShader,
  ambientVertexShader,
  particleFragmentShader,
  particleVertexShader,
  trailFragmentShader,
  trailVertexShader,
} from "@/lib/shaders";

export type MorphState = "lily" | "scatter" | "blue_cloud" | "dispersed";
export type SequencePhase = "formed" | "scattering" | "reforming";

type InputMode = "initializing" | "camera" | "pointer";

// Per-shape scatter color pairs matching the vivid volumetric models
const SCATTER_PALETTES: Record<
  ShapeId,
  { c1: [number, number, number]; c2: [number, number, number] }
> = {
  lily: { c1: [1.0, 0.302, 0.502], c2: [1.0, 0.82, 0.4] }, // gold-pink dust (#FF4D80 / #FFD166)
  dragon: { c1: [1.0, 0.2, 0.267], c2: [1.0, 0.624, 0.11] }, // fiery red/orange sparks (#FF3344 / #FF9F1C)
  butterfly: { c1: [0.0, 0.322, 1.0], c2: [0.0, 0.898, 1.0] }, // electric blue/cyan shimmer (#0052FF / #00E5FF)
  tree: { c1: [0.455, 0.776, 0.616], c2: [0.655, 0.788, 0.341] }, // green-gold leaves (#74C69D / #A7C957)
};

const SHAPE_SEQUENCE: ShapeId[] = ["lily", "dragon", "butterfly", "tree"];
const GESTURE_DEBOUNCE_MS = 400;
const AUTO_SCATTER_MS = 1500; // 1.5s swirling scatter phase
const REFORM_PHASE_MS = 1150; // ~1.15s visible spiral reforming phase

/** Procedural 64×64 soft radial round glow disc with sharp bright core (zero square edges) */
function createGlowSpriteTexture(): THREE.CanvasTexture {
  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  if (ctx) {
    const half = size / 2;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, "rgba(255,255,255,1.0)");
    grad.addColorStop(0.18, "rgba(255,255,255,0.96)");
    grad.addColorStop(0.42, "rgba(255,255,255,0.58)");
    grad.addColorStop(0.72, "rgba(255,255,255,0.16)");
    grad.addColorStop(1.0, "rgba(255,255,255,0.0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

const GOLD_R = 1.0;
const GOLD_G = 0.82; // #FFD166
const GOLD_B = 0.4;
const ROSE_R = 1.0;
const ROSE_G = 0.302; // #FF4D80
const ROSE_B = 0.502;

const DEFAULT_PARTICLE_COUNT = 14000;
const AMBIENT_DUST_COUNT = 800;
const TRAIL_POOL_SIZE = 600;
const TRAIL_LIFETIME = 0.6; // seconds
const SHAPE_DISPLAY_SCALE = 2.65; // maps normalized [-1, 1] shapes to hero viewport size
const REFORM_DELAY_MS = 2500;
const CAMERA_Z = 8.5;
const CAMERA_FOV = 45;
const FOV_SPAN = 2 * Math.tan(THREE.MathUtils.degToRad(CAMERA_FOV) / 2);

export default function PointCloudCanvas() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // UI state (minimal re-renders: physics runs purely in refs)
  const [particleCount, setParticleCount] = useState<number>(DEFAULT_PARTICLE_COUNT);
  const [repulsionStrength, setRepulsionStrength] = useState<number>(1.15);
  const [glowSize, setGlowSize] = useState<number>(1.15);
  const [mirrorCamera, setMirrorCamera] = useState<boolean>(true);
  const [showWireframeCube, setShowWireframeCube] = useState<boolean>(true);
  const [bgDimmer, setBgDimmer] = useState<number>(1.0);
  const [autoCycle, setAutoCycle] = useState<boolean>(false);
  const [cycleIntervalSec, setCycleIntervalSec] = useState<number>(3.5);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [cleanRecordMode, setCleanRecordMode] = useState<boolean>(false);
  const [activeState, setActiveState] = useState<MorphState>("lily");
  const [sequencePhase, setSequencePhase] = useState<SequencePhase>("formed");
  const [activeShapeId, setActiveShapeId] = useState<ShapeId>("lily");
  const [rightHandDetected, setRightHandDetected] = useState<boolean>(false);
  const [leftHandDetected, setLeftHandDetected] = useState<boolean>(false);
  const [customModelNotice, setCustomModelNotice] = useState<string | null>(null);
  const [loadingModelLabel, setLoadingModelLabel] = useState<string | null>(null);
  // Per-model orientation offsets (degrees) in case any .glb loads sideways or backward
  const [rotOffsets, setRotOffsets] = useState<Record<ShapeId, { x: number; y: number }>>({
    lily: { x: 0, y: 0 },
    dragon: { x: 0, y: 0 },
    butterfly: { x: 0, y: 0 },
    tree: { x: 0, y: 0 },
  });
  const rotOffsetsRef = useRef(rotOffsets);
  useEffect(() => {
    rotOffsetsRef.current = rotOffsets;
  }, [rotOffsets]);
  const [fps, setFps] = useState<number>(60);
  const [inputMode, setInputMode] = useState<InputMode>("initializing");
  const [cameraError, setCameraError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Live refs mirrored from React state for zero-overhead animation loop access
  const settingsRef = useRef({
    repulsionStrength: 1.15,
    glowSize: 1.15,
    mirrorCamera: true,
    showWireframeCube: true,
    autoCycle: false,
    cycleIntervalSec: 3.5,
    particleCount: DEFAULT_PARTICLE_COUNT,
  });

  useEffect(() => {
    settingsRef.current.repulsionStrength = repulsionStrength;
  }, [repulsionStrength]);

  useEffect(() => {
    settingsRef.current.glowSize = glowSize;
  }, [glowSize]);

  useEffect(() => {
    settingsRef.current.mirrorCamera = mirrorCamera;
  }, [mirrorCamera]);

  useEffect(() => {
    settingsRef.current.showWireframeCube = showWireframeCube;
  }, [showWireframeCube]);

  useEffect(() => {
    settingsRef.current.autoCycle = autoCycle;
  }, [autoCycle]);

  useEffect(() => {
    settingsRef.current.cycleIntervalSec = cycleIntervalSec;
  }, [cycleIntervalSec]);

  // Physics & state machine refs
  const currentStateRef = useRef<MorphState>("lily");
  const manualOverrideRef = useRef<MorphState | null>(null);
  const dispersedAtRef = useRef<number>(0);
  const lastInteractionAtRef = useRef<number>(0);
  const swipeLaunchPendingRef = useRef<{ dx: number; dy: number } | null>(null);
  const cloudSpreadScaleRef = useRef<number>(1.0);
  const cloudCenterOffsetRef = useRef({ x: 0, y: 0 });
  const energyRef = useRef<number>(0.1);
  const lightingMixRef = useRef<number>(1.0);

  // Two-hand anchor cube & debounced Open-Palm -> Fist + Auto-Cycle sequence refs
  const hasScatteredFromOpenPalmRef = useRef<boolean>(false);
  const lastGestureTransitionAtRef = useRef<number>(0);
  const sequencePhaseRef = useRef<SequencePhase>("formed");
  const phaseStartedAtRef = useRef<number>(0);
  const autoCyclePhaseRef = useRef<"hold" | "scatter">("hold");
  const autoCycleTimerStartRef = useRef<number>(0);
  const cubeTargetCenterRef = useRef({ x: 0, y: 0, z: 0 });
  const cubeCurrentCenterRef = useRef({ x: 0, y: 0, z: 0 });
  const cubeTargetScaleRef = useRef<number>(SHAPE_DISPLAY_SCALE);
  const cubeCurrentScaleRef = useRef<number>(SHAPE_DISPLAY_SCALE);
  const wheelScaleMultRef = useRef<number>(1.0);

  // Trigger rebuild/shape-switch callbacks from React UI into animation engine
  const rebuildGeometryRef = useRef<((count: number) => void) | null>(null);
  const selectShapeRef = useRef<((shapeId: ShapeId) => void) | null>(null);
  const loadCustomFileRef = useRef<((file: File) => void) | null>(null);
  // Camera retry trigger
  const [cameraAttempt, setCameraAttempt] = useState<number>(0);

  // Pointer fallback state
  const pointerRef = useRef({
    active: false,
    down: false,
    worldX: 0,
    worldY: 0,
    vx: 0,
    vy: 0,
    lastMoveAt: 0,
    lastTimeMs: 0,
  });

  const setMorphState = useCallback((next: MorphState) => {
    if (currentStateRef.current !== next) {
      currentStateRef.current = next;
      setActiveState(next);
    }
  }, []);

  const setPhase = useCallback((next: SequencePhase, nowMs?: number) => {
    if (sequencePhaseRef.current !== next) {
      sequencePhaseRef.current = next;
      phaseStartedAtRef.current = nowMs ?? performance.now();
      setSequencePhase(next);
    }
  }, []);

  // Manual preview actions
  const triggerPreviewState = useCallback(
    (target: MorphState | "reset") => {
      const now = performance.now();
      if (target === "reset" || target === "lily") {
        manualOverrideRef.current = null;
        swipeLaunchPendingRef.current = null;
        dispersedAtRef.current = 0;
        hasScatteredFromOpenPalmRef.current = false;
        wheelScaleMultRef.current = 1.0;
        cubeTargetScaleRef.current = SHAPE_DISPLAY_SCALE;
        autoCyclePhaseRef.current = "hold";
        autoCycleTimerStartRef.current = now;
        setMorphState("lily");
        setPhase("reforming", now);
        return;
      }

      if (target === "dispersed") {
        manualOverrideRef.current = null;
        hasScatteredFromOpenPalmRef.current = false;
        dispersedAtRef.current = now;
        lastInteractionAtRef.current = now;
        autoCyclePhaseRef.current = "hold";
        autoCycleTimerStartRef.current = now;
        swipeLaunchPendingRef.current = { dx: 0.92, dy: 0.36 };
        setMorphState("dispersed");
        setPhase("scattering", now);
        return;
      }

      if (target === "scatter") {
        hasScatteredFromOpenPalmRef.current = true;
        lastGestureTransitionAtRef.current = now;
        autoCyclePhaseRef.current = "scatter";
        autoCycleTimerStartRef.current = now;
        setPhase("scattering", now);
      }

      manualOverrideRef.current = target;
      lastInteractionAtRef.current = now;
      setMorphState(target);
    },
    [setMorphState, setPhase]
  );

  // Manual shape selection (also switches back to shape rest view cleanly)
  const handleSelectShape = useCallback(
    (shapeId: ShapeId) => {
      const now = performance.now();
      setActiveShapeId(shapeId);
      setCustomModelNotice(null);
      manualOverrideRef.current = null;
      swipeLaunchPendingRef.current = null;
      dispersedAtRef.current = 0;
      hasScatteredFromOpenPalmRef.current = false;
      autoCyclePhaseRef.current = "hold";
      autoCycleTimerStartRef.current = now;
      setMorphState("lily");
      setPhase("reforming", now);
      selectShapeRef.current?.(shapeId);
    },
    [setMorphState, setPhase]
  );

  // Advance to next shape in sequence: lily -> dragon -> butterfly -> tree -> lily
  const advanceToNextShape = useCallback(() => {
    const now = performance.now();
    setActiveShapeId((prev) => {
      const nextIdx = (SHAPE_SEQUENCE.indexOf(prev) + 1) % SHAPE_SEQUENCE.length;
      const nextShape = SHAPE_SEQUENCE[nextIdx];
      setCustomModelNotice(null);
      selectShapeRef.current?.(nextShape);
      return nextShape;
    });
    manualOverrideRef.current = null;
    swipeLaunchPendingRef.current = null;
    dispersedAtRef.current = 0;
    hasScatteredFromOpenPalmRef.current = false;
    autoCyclePhaseRef.current = "hold";
    autoCycleTimerStartRef.current = now;
    setMorphState("lily");
    setPhase("reforming", now);
  }, [setMorphState, setPhase]);

  // Toggle Auto-Cycle Sequence timer cleanly
  const toggleAutoCycle = useCallback(() => {
    const now = performance.now();
    setAutoCycle((prev) => {
      const next = !prev;
      autoCyclePhaseRef.current = "hold";
      autoCycleTimerStartRef.current = now;
      if (next) {
        manualOverrideRef.current = null;
        hasScatteredFromOpenPalmRef.current = false;
        setMorphState("lily");
        setPhase("formed", now);
      }
      return next;
    });
  }, [setMorphState, setPhase]);

  // Keyboard shortcuts: H = Controls, R = Clean Record, A = Auto-Cycle, 1-4 = Shapes, Space = Scatter/Next
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      const key = e.key.toLowerCase();
      if (key === "h") {
        setDrawerOpen((prev) => !prev);
      } else if (key === "r") {
        setCleanRecordMode((prev) => {
          const next = !prev;
          if (next) setDrawerOpen(false);
          return next;
        });
      } else if (key === "a") {
        toggleAutoCycle();
      } else if (key === "1") {
        handleSelectShape("lily");
      } else if (key === "2") {
        handleSelectShape("dragon");
      } else if (key === "3") {
        handleSelectShape("butterfly");
      } else if (key === "4") {
        handleSelectShape("tree");
      } else if (e.code === "Space") {
        e.preventDefault();
        const now = performance.now();
        if (now - lastGestureTransitionAtRef.current < GESTURE_DEBOUNCE_MS) return;
        lastGestureTransitionAtRef.current = now;
        if (hasScatteredFromOpenPalmRef.current || currentStateRef.current === "scatter") {
          advanceToNextShape();
        } else {
          hasScatteredFromOpenPalmRef.current = true;
          manualOverrideRef.current = "scatter";
          setMorphState("scatter");
          setPhase("scattering", now);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [advanceToNextShape, handleSelectShape, setMorphState, setPhase, toggleAutoCycle]);

  // Main Three.js + Webcam + MediaPipe HandLandmarker lifecycle
  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    const container = containerRef.current;
    if (!canvas || !video || !container) return;

    let isMounted = true;
    let rafId = 0;
    let mediaStream: MediaStream | null = null;
    let handTracker: HandTracker | null = null;
    let cameraReady = false;
    let trackerReady = false;

    // --- Three.js Renderer, Scene & Camera ---
    const renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setClearColor(0x000000, 0);
    // Cap DPR at 1.5 for locked 50–60 FPS on high-DPI laptop GPUs/iGPUs
    const getPixelRatio = () => Math.min(window.devicePixelRatio || 1, 1.5);
    renderer.setPixelRatio(getPixelRatio());

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      CAMERA_FOV,
      Math.max(container.clientWidth, 1) / Math.max(container.clientHeight, 1),
      0.1,
      60
    );
    camera.position.set(0, 0, CAMERA_Z);

    let visibleHeight = FOV_SPAN * CAMERA_Z;
    let visibleWidth = visibleHeight * camera.aspect;

    const handleResize = () => {
      if (!container) return;
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      const aspect = w / h;
      camera.aspect = aspect;

      const dynamicZ = Math.max(
        CAMERA_Z,
        6.8 / (FOV_SPAN * Math.max(aspect, 0.45))
      );
      camera.position.z = dynamicZ;
      camera.updateProjectionMatrix();

      renderer.setSize(w, h, false);
      const dpr = getPixelRatio();
      renderer.setPixelRatio(dpr);
      material.uniforms.uPixelRatio.value = dpr;
      ambientMat.uniforms.uPixelRatio.value = dpr;
      trailMat.uniforms.uPixelRatio.value = dpr;
      visibleHeight = FOV_SPAN * dynamicZ;
      visibleWidth = visibleHeight * aspect;
    };

    // --- Three.js Lighting for Crisp Solid .glb Meshes ---
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.72);
    const hemiLight = new THREE.HemisphereLight(0xfff4f8, 0x2a2438, 0.65);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.85);
    keyLight.position.set(4, 7, 6);
    const rimLight = new THREE.DirectionalLight(0xc8dcff, 0.65);
    rimLight.position.set(-5, 3, -4);
    scene.add(ambientLight, hemiLight, keyLight, rimLight);

    // Parent anchor shared 1:1 between solid .glb meshes & particle cloud transforms
    const solidAnchor = new THREE.Group();
    solidAnchor.rotation.order = "ZXY";
    scene.add(solidAnchor);

    // --- Procedural Soft Radial Round Glow Disc Sprite Texture ---
    const spriteTexture = createGlowSpriteTexture();
    const normalRotMatrix = new THREE.Matrix3();
    const tempEuler = new THREE.Euler();
    const tempQuat = new THREE.Quaternion();
    const tempMat4 = new THREE.Matrix4();

    // --- Volumetric 3D-Lit Particle Material (cross-faded smoothly with solid .glb mesh) ---
    const material = new THREE.ShaderMaterial({
      vertexShader: particleVertexShader,
      fragmentShader: particleFragmentShader,
      uniforms: {
        uTime: { value: 0 },
        uPixelRatio: { value: getPixelRatio() },
        uGlowStrength: { value: settingsRef.current.glowSize },
        uGlobalOpacity: { value: 1.0 },
        uEnergy: { value: 0.1 },
        uLightingMix: { value: 1.0 },
        uNormalRot: { value: normalRotMatrix },
        uLightDir: { value: new THREE.Vector3(0.42, 0.78, 0.72).normalize() },
        uSpriteTex: { value: spriteTexture },
      },
      transparent: true,
      depthWrite: true,
      depthTest: true,
      blending: THREE.NormalBlending,
    });

    // Dynamic physics arrays & per-shape cache (all shapes fit cleanly inside [-0.85, 0.85])
    let count = settingsRef.current.particleCount;
    const shapeCache = new Map<ShapeId, NormalizedShapeData>();
    const solidGroupsMounted = new Set<THREE.Group>();
    let currentShapeId: ShapeId = "lily";

    const mountSolidGroup = (shape: NormalizedShapeData) => {
      if (shape.solidGroup && !solidGroupsMounted.has(shape.solidGroup)) {
        shape.solidGroup.visible = false;
        solidAnchor.add(shape.solidGroup);
        solidGroupsMounted.add(shape.solidGroup);
      }
    };

    const hideAllSolidGroups = () => {
      solidGroupsMounted.forEach((grp) => {
        grp.visible = false;
      });
    };

    const getOrBuildShape = (shapeId: ShapeId, n: number): NormalizedShapeData => {
      const cached = shapeCache.get(shapeId);
      if (cached && cached.positions.length === n * 3) return cached;
      const built = generateProceduralShape(shapeId, n);
      shapeCache.set(shapeId, built);
      return built;
    };

    let activeShape: NormalizedShapeData = getOrBuildShape(currentShapeId, count);
    let nebula = generateBlueCloud(count);

    // Hybrid cross-fade opacities
    let solidOpacity = 0.0;
    let particleOpacity = 1.0;
    let prevScatterFrame = false;

    const syncShapeStaticAttributes = (shape: NormalizedShapeData) => {
      const normAttr = geometry.getAttribute("aNormal") as THREE.BufferAttribute;
      const densAttr = geometry.getAttribute("aDensity") as THREE.BufferAttribute;
      const phaseAttr = geometry.getAttribute("aPhase") as THREE.BufferAttribute;
      normAttr.array = shape.normals;
      densAttr.array = shape.density;
      phaseAttr.array = shape.phases;
      normAttr.needsUpdate = true;
      densAttr.needsUpdate = true;
      phaseAttr.needsUpdate = true;
    };

    // Sequentially load all 4 exact .glb models from public/models/ (current shape first!)
    const inFlight = new Set<string>();
    const tryLoadModel = async (shapeId: ShapeId, n: number) => {
      const key = `${shapeId}:${n}`;
      if (inFlight.has(key)) return;
      const existing = shapeCache.get(shapeId);
      if (existing && existing.source === "custom" && existing.positions.length === n * 3) {
        return;
      }
      inFlight.add(key);
      try {
        if (currentShapeId === shapeId) {
          setLoadingModelLabel(`Loading ${SHAPE_META_MAP[shapeId].label}…`);
        }
        const custom = await loadOptionalCustomModel(shapeId, n);
        if (!isMounted || !custom || count !== n) return;
        mountSolidGroup(custom);
        shapeCache.set(shapeId, custom);
        if (currentShapeId === shapeId) {
          hideAllSolidGroups();
          activeShape = custom;
          syncShapeStaticAttributes(custom);
          // Fade directly into crisp solid mesh once initial .glb arrives while FORMED
          if (currentStateRef.current === "lily" && sequencePhaseRef.current === "formed") {
            solidOpacity = 0.12;
          }
          setCustomModelNotice(
            `Loaded ${SHAPE_META_MAP[shapeId].modelUrl.split("/").pop()}`
          );
          setLoadingModelLabel(null);
        }
      } finally {
        inFlight.delete(key);
        if (isMounted && currentShapeId === shapeId) {
          setLoadingModelLabel(null);
        }
      }
    };

    const preloadAllModels = async (priority: ShapeId, n: number) => {
      await tryLoadModel(priority, n);
      for (const sId of SHAPE_SEQUENCE) {
        if (!isMounted || count !== n) return;
        if (sId === priority) continue;
        // Brief main-thread yield between background GLB loads so camera & UI stay responsive
        await new Promise((resolve) => setTimeout(resolve, 140));
        await tryLoadModel(sId, n);
      }
    };

    let positions = new Float32Array(count * 3);
    let velocities = new Float32Array(count * 3);
    let colors = new Float32Array(count * 3);
    let sizes = new Float32Array(count);
    let alphas = new Float32Array(count);
    let disperseTargets = new Float32Array(count * 3);

    let geometry = new THREE.BufferGeometry();
    let points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;

    const disposeAllSolidGroups = () => {
      shapeCache.forEach((shape) => {
        if (shape.solidMaterials) {
          for (let i = 0; i < shape.solidMaterials.length; i++) {
            shape.solidMaterials[i].material.dispose();
          }
        }
        if (shape.extraTextures) {
          for (let i = 0; i < shape.extraTextures.length; i++) {
            shape.extraTextures[i].dispose();
          }
        }
        if (shape.solidGroup) {
          solidAnchor.remove(shape.solidGroup);
          solidGroupsMounted.delete(shape.solidGroup);
        }
      });
    };

    const initBuffers = (newCount: number) => {
      count = newCount;
      disposeAllSolidGroups();
      shapeCache.clear();
      activeShape = getOrBuildShape(currentShapeId, count);
      nebula = generateBlueCloud(count);
      solidOpacity = 0.0;
      particleOpacity = 1.0;

      positions = new Float32Array(count * 3);
      velocities = new Float32Array(count * 3);
      colors = new Float32Array(count * 3);
      sizes = new Float32Array(count);
      alphas = new Float32Array(count);
      disperseTargets = new Float32Array(count * 3);

      // Initialize particles directly in active shape (scaled from [-1, 1] to hero world size)
      const tiltX = SHAPE_META_MAP[currentShapeId].defaultTiltX;
      const cosTilt = Math.cos(tiltX);
      const sinTilt = Math.sin(tiltX);
      for (let i = 0; i < count; i++) {
        const o = i * 3;
        const lx = activeShape.positions[o] * SHAPE_DISPLAY_SCALE;
        const ly = activeShape.positions[o + 1] * SHAPE_DISPLAY_SCALE;
        const lz = activeShape.positions[o + 2] * SHAPE_DISPLAY_SCALE;

        positions[o] = lx;
        positions[o + 1] = ly * cosTilt - lz * sinTilt;
        positions[o + 2] = ly * sinTilt + lz * cosTilt;

        colors[o] = activeShape.colors[o];
        colors[o + 1] = activeShape.colors[o + 1];
        colors[o + 2] = activeShape.colors[o + 2];

        sizes[i] = activeShape.sizes[i];
        alphas[i] = 0.96;
      }

      const newGeom = new THREE.BufferGeometry();
      newGeom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      newGeom.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));
      newGeom.setAttribute("aNormal", new THREE.BufferAttribute(activeShape.normals, 3));
      newGeom.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
      newGeom.setAttribute("aDensity", new THREE.BufferAttribute(activeShape.density, 1));
      newGeom.setAttribute("aPhase", new THREE.BufferAttribute(activeShape.phases, 1));
      newGeom.setAttribute("aAlpha", new THREE.BufferAttribute(alphas, 1));

      if (points) {
        scene.remove(points);
        geometry.dispose();
      }
      geometry = newGeom;
      points = new THREE.Points(geometry, material);
      points.frustumCulled = false;
      scene.add(points);

      void preloadAllModels(currentShapeId, count);
    };

    initBuffers(count);

    rebuildGeometryRef.current = (newCount: number) => {
      if (newCount === count) return;
      initBuffers(newCount);
      settingsRef.current.particleCount = newCount;
    };

    selectShapeRef.current = (shapeId: ShapeId) => {
      hideAllSolidGroups();
      currentShapeId = shapeId;
      activeShape = getOrBuildShape(shapeId, count);
      syncShapeStaticAttributes(activeShape);
      solidOpacity = 0.0;
      particleOpacity = 1.0;
      if (activeShape.source === "custom") {
        mountSolidGroup(activeShape);
        setCustomModelNotice(
          `Active: ${SHAPE_META_MAP[shapeId].modelUrl.split("/").pop()}`
        );
        setLoadingModelLabel(null);
      } else {
        void tryLoadModel(shapeId, count);
      }
    };

    loadCustomFileRef.current = (file: File) => {
      void (async () => {
        try {
          const custom = await loadCustomModelFromFile(file, currentShapeId, count);
          if (!isMounted) return;
          if (custom) {
            hideAllSolidGroups();
            mountSolidGroup(custom);
            shapeCache.set(currentShapeId, custom);
            activeShape = custom;
            syncShapeStaticAttributes(custom);
            solidOpacity = 0.12;
            setCustomModelNotice(`Sampled ${file.name}`);
          } else {
            setCustomModelNotice("No mesh geometry found in file.");
          }
        } catch {
          if (isMounted) setCustomModelNotice("Failed to parse 3D model.");
        }
      })();
    };

    // --- Ambient Floating Bokeh Dust Layer (1,500 GPU-driven particles) ---
    const ambientPos = new Float32Array(AMBIENT_DUST_COUNT * 3);
    const ambientSize = new Float32Array(AMBIENT_DUST_COUNT);
    const ambientPhase = new Float32Array(AMBIENT_DUST_COUNT);
    const ambientSpeed = new Float32Array(AMBIENT_DUST_COUNT);
    const ambientDrift = new Float32Array(AMBIENT_DUST_COUNT * 3);

    for (let i = 0; i < AMBIENT_DUST_COUNT; i++) {
      const o = i * 3;
      // Wide frustum coverage so 16:9 desktop and 9:16 portrait Reels are filled edge-to-edge
      ambientPos[o] = (Math.random() * 2 - 1) * 9.5;
      ambientPos[o + 1] = (Math.random() * 2 - 1) * 5.0;
      ambientPos[o + 2] = -4.2 + Math.random() * 8.2;

      ambientSize[i] = 0.045 + Math.pow(Math.random(), 1.8) * 0.14;
      ambientPhase[i] = Math.random();
      ambientSpeed[i] = 0.35 + Math.random() * 0.75;
      ambientDrift[o] = Math.random() * Math.PI * 2;
      ambientDrift[o + 1] = Math.random() * Math.PI * 2;
      ambientDrift[o + 2] = Math.random() * Math.PI * 2;
    }

    const ambientGeom = new THREE.BufferGeometry();
    ambientGeom.setAttribute("position", new THREE.BufferAttribute(ambientPos, 3));
    ambientGeom.setAttribute("aSize", new THREE.BufferAttribute(ambientSize, 1));
    ambientGeom.setAttribute("aPhase", new THREE.BufferAttribute(ambientPhase, 1));
    ambientGeom.setAttribute("aSpeed", new THREE.BufferAttribute(ambientSpeed, 1));
    ambientGeom.setAttribute("aDrift", new THREE.BufferAttribute(ambientDrift, 3));

    const ambientMat = new THREE.ShaderMaterial({
      vertexShader: ambientVertexShader,
      fragmentShader: ambientFragmentShader,
      uniforms: {
        uTime: { value: 0 },
        uPixelRatio: { value: getPixelRatio() },
        uGlowSize: { value: settingsRef.current.glowSize },
        uTintColor: { value: new THREE.Color(0xffb7e2) },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const ambientPoints = new THREE.Points(ambientGeom, ambientMat);
    ambientPoints.frustumCulled = false;
    scene.add(ambientPoints);

    // --- Hand Velocity Trail Micro-Sparks Pool (900 sparks, 0.6s lifetime) ---
    const trailPos = new Float32Array(TRAIL_POOL_SIZE * 3);
    const trailVel = new Float32Array(TRAIL_POOL_SIZE * 3);
    const trailCol = new Float32Array(TRAIL_POOL_SIZE * 3);
    const trailSize = new Float32Array(TRAIL_POOL_SIZE);
    const trailLife = new Float32Array(TRAIL_POOL_SIZE);
    let trailCursor = 0;
    let trailAnyAlive = false;

    const trailGeom = new THREE.BufferGeometry();
    trailGeom.setAttribute("position", new THREE.BufferAttribute(trailPos, 3));
    trailGeom.setAttribute("aColor", new THREE.BufferAttribute(trailCol, 3));
    trailGeom.setAttribute("aSize", new THREE.BufferAttribute(trailSize, 1));
    trailGeom.setAttribute("aLife", new THREE.BufferAttribute(trailLife, 1));

    const trailMat = new THREE.ShaderMaterial({
      vertexShader: trailVertexShader,
      fragmentShader: trailFragmentShader,
      uniforms: {
        uPixelRatio: { value: getPixelRatio() },
        uGlowSize: { value: settingsRef.current.glowSize },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const trailPoints = new THREE.Points(trailGeom, trailMat);
    trailPoints.frustumCulled = false;
    scene.add(trailPoints);

    // --- Subtle Transparent White 3D Wireframe Bounding Cube + 8 Glowing Corner Spheres ---
    const cubeGroup = new THREE.Group();
    const boxGeom = new THREE.BoxGeometry(2, 2, 2);
    const edgesGeom = new THREE.EdgesGeometry(boxGeom);
    const cubeLineMat = new THREE.LineBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    });
    const cubeLines = new THREE.LineSegments(edgesGeom, cubeLineMat);
    cubeGroup.add(cubeLines);

    const cornerSphereGeom = new THREE.SphereGeometry(0.028, 12, 12);
    const cornerSphereMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
    });
    const cornerGlowMat = new THREE.SpriteMaterial({
      map: spriteTexture,
      color: 0xffffff,
      transparent: true,
      opacity: 0.58,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const cornerSigns: [number, number, number][] = [
      [-1, -1, -1],
      [1, -1, -1],
      [-1, 1, -1],
      [1, 1, -1],
      [-1, -1, 1],
      [1, -1, 1],
      [-1, 1, 1],
      [1, 1, 1],
    ];
    for (let c = 0; c < cornerSigns.length; c++) {
      const [sx, sy, sz] = cornerSigns[c];
      const dot = new THREE.Mesh(cornerSphereGeom, cornerSphereMat);
      dot.position.set(sx, sy, sz);
      cubeGroup.add(dot);

      const halo = new THREE.Sprite(cornerGlowMat);
      halo.position.set(sx, sy, sz);
      halo.scale.setScalar(0.18);
      cubeGroup.add(halo);
    }
    cubeGroup.scale.setScalar(SHAPE_DISPLAY_SCALE);
    scene.add(cubeGroup);

    const emitTrailSpark = (
      x: number,
      y: number,
      z: number,
      vx: number,
      vy: number,
      r: number,
      g: number,
      b: number,
      size: number
    ) => {
      const idx = trailCursor;
      trailCursor = (trailCursor + 1) % TRAIL_POOL_SIZE;
      const o = idx * 3;

      trailPos[o] = x + (Math.random() - 0.5) * 0.08;
      trailPos[o + 1] = y + (Math.random() - 0.5) * 0.08;
      trailPos[o + 2] = z + (Math.random() - 0.5) * 0.08;

      // Inherit subtle backward drift + playful radial scatter
      trailVel[o] = -vx * 0.09 + (Math.random() - 0.5) * 1.15;
      trailVel[o + 1] = -vy * 0.09 + (Math.random() - 0.5) * 1.15 + 0.18;
      trailVel[o + 2] = (Math.random() - 0.5) * 0.9;

      trailCol[o] = r;
      trailCol[o + 1] = g;
      trailCol[o + 2] = b;

      trailSize[idx] = size;
      trailLife[idx] = 1.0;
      trailAnyAlive = true;
    };

    const tintTarget = new THREE.Color(0xffb7e2);

    handleResize();
    window.addEventListener("resize", handleResize);

    // --- Pointer Fallback Events (simulate hand when webcam unavailable or hovered) ---
    const updatePointerWorld = (clientX: number, clientY: number, nowMs: number) => {
      const rect = container.getBoundingClientRect();
      const nx = (clientX - rect.left) / Math.max(rect.width, 1);
      const ny = (clientY - rect.top) / Math.max(rect.height, 1);
      const wx = (nx - 0.5) * visibleWidth;
      const wy = -(ny - 0.5) * visibleHeight;

      const p = pointerRef.current;
      if (p.lastTimeMs > 0 && nowMs - p.lastTimeMs < 180) {
        const dt = Math.max(0.012, (nowMs - p.lastTimeMs) / 1000);
        const instVx = (wx - p.worldX) / dt;
        const instVy = (wy - p.worldY) / dt;
        p.vx = p.vx * 0.5 + instVx * 0.5;
        p.vy = p.vy * 0.5 + instVy * 0.5;
      } else {
        p.vx = 0;
        p.vy = 0;
      }
      p.worldX = wx;
      p.worldY = wy;
      p.lastTimeMs = nowMs;
      p.lastMoveAt = nowMs;
      p.active = true;
    };

    const onPointerMove = (e: PointerEvent) => {
      updatePointerWorld(e.clientX, e.clientY, performance.now());
      // Fast mouse flick simulates swipe dispersion in pointer fallback mode
      if (!cameraReady) {
        const p = pointerRef.current;
        const spd = Math.hypot(p.vx, p.vy);
        if (spd > 18.5 && currentStateRef.current !== "dispersed") {
          manualOverrideRef.current = null;
          dispersedAtRef.current = performance.now();
          lastInteractionAtRef.current = performance.now();
          swipeLaunchPendingRef.current = {
            dx: p.vx / spd,
            dy: p.vy / spd,
          };
          setMorphState("dispersed");
        }
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      updatePointerWorld(e.clientX, e.clientY, performance.now());
      pointerRef.current.down = true;
    };

    const onPointerUp = () => {
      pointerRef.current.down = false;
    };

    const onPointerLeave = () => {
      pointerRef.current.active = false;
      pointerRef.current.down = false;
    };

    const onDoubleClick = () => {
      if (!cameraReady) {
        triggerPreviewState("reset");
      }
    };

    const onWheel = (e: WheelEvent) => {
      if (!cameraReady) {
        wheelScaleMultRef.current = THREE.MathUtils.clamp(
          wheelScaleMultRef.current - e.deltaY * 0.0008,
          0.52,
          1.75
        );
      }
    };

    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("dblclick", onDoubleClick);
    canvas.addEventListener("wheel", onWheel, { passive: true });

    // --- Webcam & MediaPipe Initialization ---
    const startCameraAndTracker = async () => {
      setInputMode("initializing");
      setCameraError(null);

      if (
        typeof navigator === "undefined" ||
        !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia
      ) {
        if (!isMounted) return;
        setInputMode("pointer");
        setCameraError("Webcam not available — using pointer interaction.");
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            facingMode: "user",
          },
          audio: false,
        });

        if (!isMounted) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        mediaStream = stream;
        video.srcObject = stream;
        await video.play();
        cameraReady = true;

        // Initialize MediaPipe HandLandmarker (GPU delegate w/ CPU fallback)
        const tracker = new HandTracker();
        handTracker = tracker;
        await tracker.initialize();

        if (!isMounted) {
          tracker.dispose();
          return;
        }

        trackerReady = true;
        setInputMode("camera");
      } catch (err) {
        if (!isMounted) return;
        if (mediaStream) {
          mediaStream.getTracks().forEach((t) => t.stop());
          mediaStream = null;
        }
        cameraReady = false;
        trackerReady = false;
        setInputMode("pointer");
        const message =
          err instanceof Error && err.name === "NotAllowedError"
            ? "Camera permission denied — pointer mode active."
            : "Camera unavailable — pointer mode active.";
        setCameraError(message);
      }
    };

    void startCameraAndTracker();

    // --- Pre-allocated scratch buffers for zero-GC 60 FPS loop ---
    const activeHands: {
      handedness: "Left" | "Right";
      x: number;
      y: number;
      z: number;
      vx: number;
      vy: number;
      speed: number;
      pinchScaleFactor: number;
      isOpen: boolean;
      isClosedFist: boolean;
      isPinch: boolean;
      emitters: { x: number; y: number; z: number }[];
    }[] = [];

    let prevRightVisible = false;
    let prevLeftVisible = false;

    let lastFrameTime = performance.now();
    let fpsAccumulator = 0;
    let fpsFrames = 0;
    let lastFpsUpdate = lastFrameTime;

    const launchSwipeBurst = (dx: number, dy: number) => {
      const normLen = Math.hypot(dx, dy) || 1;
      const ndx = dx / normLen;
      const ndy = dy / normLen;
      for (let i = 0; i < count; i++) {
        const o = i * 3;
        const ph = activeShape.phases[i];
        const scatterMag = 7.5 + ph * 11.5;
        const perpX = -ndy * (ph - 0.5) * 9.0;
        const perpY = ndx * (ph - 0.5) * 9.0;

        velocities[o] += ndx * scatterMag + perpX + activeShape.scatterDirs[o] * 3.8;
        velocities[o + 1] += ndy * scatterMag + perpY + activeShape.scatterDirs[o + 1] * 3.8;
        velocities[o + 2] += (ph - 0.5) * 6.5 + activeShape.scatterDirs[o + 2] * 3.2;

        // Drift target far outside viewport along swipe vector
        disperseTargets[o] = ndx * (10.5 + ph * 6.5) + (activeShape.scatterDirs[o] * 3.5);
        disperseTargets[o + 1] = ndy * (8.5 + ph * 5.0) + (activeShape.scatterDirs[o + 1] * 3.5);
        disperseTargets[o + 2] = -2.2 + (ph - 0.5) * 5.5;
      }
    };

    const animate = (nowMs: number) => {
      if (!isMounted) return;
      rafId = requestAnimationFrame(animate);

      const rawDt = (nowMs - lastFrameTime) / 1000;
      const dt = Math.min(Math.max(rawDt, 0.001), 0.05);
      lastFrameTime = nowMs;
      const elapsed = nowMs * 0.001;

      // Update smoothed FPS readout ~4x per second
      fpsAccumulator += rawDt;
      fpsFrames++;
      if (nowMs - lastFpsUpdate >= 260) {
        const avg = fpsAccumulator / Math.max(fpsFrames, 1);
        setFps(Math.min(120, Math.round(1 / Math.max(avg, 0.001))));
        fpsAccumulator = 0;
        fpsFrames = 0;
        lastFpsUpdate = nowMs;
      }

      // --- 1. Detect Hands (Right = Anchor & Cube, Left = Scatter / Rebuild) ---
      activeHands.length = 0;
      let rightHand: (typeof activeHands)[number] | null = null;
      let leftHand: (typeof activeHands)[number] | null = null;
      let dualSpread = false;
      let dualSpreadDist = 0;
      let triggeredSwipe: { dx: number; dy: number } | null = null;
      let sumHandX = 0;
      let sumHandY = 0;

      if (cameraReady && trackerReady && handTracker && video) {
        const frame = handTracker.detect(
          video,
          nowMs,
          settingsRef.current.mirrorCamera,
          visibleWidth,
          visibleHeight
        );

        if (frame) {
          latestHandsRef.hands = frame.hands;
          latestHandsRef.dualSpread = frame.isDualHandSpread;
          latestHandsRef.dualSpreadDist = frame.dualHandSpread;
          latestHandsRef.updatedAt = nowMs;
        }

        // Expire hands quickly if they leave the frame
        if (nowMs - latestHandsRef.updatedAt < 180) {
          const hands = latestHandsRef.hands;
          dualSpread = latestHandsRef.dualSpread;
          dualSpreadDist = latestHandsRef.dualSpreadDist;

          for (let h = 0; h < hands.length; h++) {
            const hd = hands[h];
            const entry = {
              handedness: hd.handedness,
              x: hd.worldX,
              y: hd.worldY,
              z: hd.worldZ,
              vx: hd.vx,
              vy: hd.vy,
              speed: hd.speed,
              pinchScaleFactor: hd.pinchScaleFactor,
              isOpen: hd.isOpenPalm,
              isClosedFist: hd.isClosedFist,
              isPinch: hd.isPinching,
              emitters: hd.emitters,
            };
            activeHands.push(entry);
            if (hd.handedness === "Right") rightHand = entry;
            else leftHand = entry;
            sumHandX += hd.worldX;
            sumHandY += hd.worldY;
            if (hd.isFastSwipe && !triggeredSwipe) {
              triggeredSwipe = { dx: hd.swipeDirX, dy: hd.swipeDirY };
            }
          }
        }
      } else {
        // Graceful Pointer Fallback (simulates hand tracking smoothly)
        const p = pointerRef.current;
        if (p.active && (p.down || nowMs - p.lastMoveAt < 1400)) {
          const speed = Math.hypot(p.vx, p.vy);
          const entry = {
            handedness: "Left" as const,
            x: p.worldX,
            y: p.worldY,
            z: 0,
            vx: p.vx,
            vy: p.vy,
            speed,
            pinchScaleFactor: wheelScaleMultRef.current,
            isOpen: !p.down,
            isClosedFist: false,
            isPinch: p.down,
            emitters: [{ x: p.worldX, y: p.worldY, z: 0 }],
          };
          activeHands.push(entry);
          leftHand = entry;
          sumHandX = p.worldX;
          sumHandY = p.worldY;
          // Decay pointer velocity gently when stationary
          p.vx *= 0.86;
          p.vy *= 0.86;
        }
      }

      // Sync tiny HUD R/L hand indicator badges only on visibility changes
      const rightNow = Boolean(rightHand && cameraReady);
      const leftNow = Boolean(leftHand && cameraReady);
      if (rightNow !== prevRightVisible) {
        prevRightVisible = rightNow;
        setRightHandDetected(rightNow);
      }
      if (leftNow !== prevLeftVisible) {
        prevLeftVisible = leftNow;
        setLeftHandDetected(leftNow);
      }

      // --- 2. Right Hand = Anchor & Scale 3D Wireframe Cube ---
      if (rightHand && cameraReady) {
        cubeTargetCenterRef.current.x = rightHand.x;
        cubeTargetCenterRef.current.y = rightHand.y;
        cubeTargetCenterRef.current.z = rightHand.z * 0.45;
        cubeTargetScaleRef.current = THREE.MathUtils.clamp(
          SHAPE_DISPLAY_SCALE * rightHand.pinchScaleFactor,
          1.25,
          4.45
        );
      } else {
        cubeTargetCenterRef.current.x = 0;
        cubeTargetCenterRef.current.y = 0;
        cubeTargetCenterRef.current.z = 0;
        cubeTargetScaleRef.current = THREE.MathUtils.clamp(
          SHAPE_DISPLAY_SCALE * wheelScaleMultRef.current,
          1.25,
          4.45
        );
      }

      const cubeLerp = 1 - Math.exp(-8.5 * dt);
      const curC = cubeCurrentCenterRef.current;
      const tgtC = cubeTargetCenterRef.current;
      curC.x += (tgtC.x - curC.x) * cubeLerp;
      curC.y += (tgtC.y - curC.y) * cubeLerp;
      curC.z += (tgtC.z - curC.z) * cubeLerp;
      cubeCurrentScaleRef.current +=
        (cubeTargetScaleRef.current - cubeCurrentScaleRef.current) * cubeLerp;
      const cubeScale = cubeCurrentScaleRef.current;

      // --- 3. Two-Hand Debounced State Machine + Optional Auto-Cycle Sequence ---
      const hasHands = activeHands.length > 0;
      const canTransition = nowMs - lastGestureTransitionAtRef.current >= GESTURE_DEBOUNCE_MS;
      const advanceInternalShape = () => {
        hideAllSolidGroups();
        const nextIdx = (SHAPE_SEQUENCE.indexOf(currentShapeId) + 1) % SHAPE_SEQUENCE.length;
        const nextShapeId = SHAPE_SEQUENCE[nextIdx];
        currentShapeId = nextShapeId;
        activeShape = getOrBuildShape(nextShapeId, count);
        syncShapeStaticAttributes(activeShape);
        solidOpacity = 0.0;
        particleOpacity = 1.0;
        if (activeShape.source === "custom") {
          mountSolidGroup(activeShape);
        } else {
          void tryLoadModel(nextShapeId, count);
        }

        setActiveShapeId(nextShapeId);
        setCustomModelNotice(
          activeShape.source === "custom"
            ? `Active: ${SHAPE_META_MAP[nextShapeId].modelUrl.split("/").pop()}`
            : null
        );
        setMorphState("lily");
        setPhase("reforming", nowMs);
      };

      if (cameraReady && leftHand) {
        // Left Hand Open Palm (4-5 fingers extended) -> Dissolve / Scatter inside cube
        if (leftHand.isOpen) {
          lastInteractionAtRef.current = nowMs;
          if (
            (!hasScatteredFromOpenPalmRef.current || currentStateRef.current !== "scatter") &&
            canTransition &&
            currentStateRef.current !== "dispersed"
          ) {
            manualOverrideRef.current = null;
            hasScatteredFromOpenPalmRef.current = true;
            lastGestureTransitionAtRef.current = nowMs;
            autoCyclePhaseRef.current = "scatter";
            autoCycleTimerStartRef.current = nowMs;
            setMorphState("scatter");
            setPhase("scattering", nowMs);
          }
        }
        // Left Hand Closed Fist (after Open Palm) -> Rebuild into next model in sequence!
        else if (leftHand.isClosedFist && hasScatteredFromOpenPalmRef.current && canTransition) {
          lastGestureTransitionAtRef.current = nowMs;
          hasScatteredFromOpenPalmRef.current = false;
          manualOverrideRef.current = null;
          swipeLaunchPendingRef.current = null;
          dispersedAtRef.current = 0;
          autoCyclePhaseRef.current = "hold";
          autoCycleTimerStartRef.current = nowMs;
          advanceInternalShape();
        }
      }

      // Fast swipe still triggers dramatic off-screen dispersion + 2.5s auto-reform
      if (triggeredSwipe && nowMs - dispersedAtRef.current > 900) {
        manualOverrideRef.current = null;
        hasScatteredFromOpenPalmRef.current = false;
        dispersedAtRef.current = nowMs;
        lastInteractionAtRef.current = nowMs;
        autoCyclePhaseRef.current = "hold";
        autoCycleTimerStartRef.current = nowMs;
        swipeLaunchPendingRef.current = triggeredSwipe;
        setMorphState("dispersed");
        setPhase("scattering", nowMs);
      } else if (manualOverrideRef.current !== null) {
        setMorphState(manualOverrideRef.current);
      } else if (currentStateRef.current === "dispersed") {
        const timeSinceDisperse = nowMs - dispersedAtRef.current;
        if (timeSinceDisperse >= REFORM_DELAY_MS) {
          autoCyclePhaseRef.current = "hold";
          autoCycleTimerStartRef.current = nowMs;
          setMorphState("lily");
          setPhase("reforming", nowMs);
        }
      } else if (
        settingsRef.current.autoCycle &&
        !(cameraReady && leftHand && (leftHand.isOpen || leftHand.isClosedFist))
      ) {
        // Auto-Interval Mode: hold (2s-8s, default 3.5s) -> scatter (1.5s) -> reform next model
        if (autoCycleTimerStartRef.current === 0) {
          autoCycleTimerStartRef.current = nowMs;
        }
        const elapsedInPhase = nowMs - autoCycleTimerStartRef.current;
        const holdMs = settingsRef.current.cycleIntervalSec * 1000;

        if (autoCyclePhaseRef.current === "hold") {
          if (elapsedInPhase >= holdMs) {
            autoCyclePhaseRef.current = "scatter";
            autoCycleTimerStartRef.current = nowMs;
            hasScatteredFromOpenPalmRef.current = true;
            setMorphState("scatter");
            setPhase("scattering", nowMs);
          }
        } else {
          if (elapsedInPhase >= AUTO_SCATTER_MS) {
            autoCyclePhaseRef.current = "hold";
            autoCycleTimerStartRef.current = nowMs;
            hasScatteredFromOpenPalmRef.current = false;
            advanceInternalShape();
          }
        }
      } else if (!cameraReady && !settingsRef.current.autoCycle) {
        // Gentle pointer fallback when camera is unavailable & Auto-Cycle is off
        const nearFlower =
          leftHand !== null &&
          Math.hypot(leftHand.x - curC.x, leftHand.y - curC.y) < cubeScale * 1.05;
        if (leftHand?.isPinch) {
          lastInteractionAtRef.current = nowMs;
          setMorphState("blue_cloud");
        } else if (nearFlower) {
          lastInteractionAtRef.current = nowMs;
          setMorphState("scatter");
          setPhase("scattering", nowMs);
        } else if (
          currentStateRef.current === "scatter" ||
          currentStateRef.current === "blue_cloud"
        ) {
          if (nowMs - lastInteractionAtRef.current > 450) {
            setMorphState("lily");
            setPhase("reforming", nowMs);
          }
        }
      }

      // Automatically transition Reforming -> Formed once spring physics converge
      if (
        currentStateRef.current === "lily" &&
        sequencePhaseRef.current === "reforming" &&
        nowMs - phaseStartedAtRef.current >= REFORM_PHASE_MS
      ) {
        setPhase("formed", nowMs);
      }

      // Fire one-shot velocity impulse when entering dispersed swipe
      if (swipeLaunchPendingRef.current) {
        launchSwipeBurst(
          swipeLaunchPendingRef.current.dx,
          swipeLaunchPendingRef.current.dy
        );
        swipeLaunchPendingRef.current = null;
      }

      // Dynamic blue cloud width scaling (dual-hand spread) & subtle hand parallax
      const targetSpreadScale = dualSpread
        ? THREE.MathUtils.clamp(dualSpreadDist / 3.1, 0.85, 1.55)
        : 1.0;
      cloudSpreadScaleRef.current = THREE.MathUtils.lerp(
        cloudSpreadScaleRef.current,
        targetSpreadScale,
        0.09
      );

      const avgHandX = hasHands ? sumHandX / activeHands.length : 0;
      const avgHandY = hasHands ? sumHandY / activeHands.length : 0;
      cloudCenterOffsetRef.current.x = THREE.MathUtils.lerp(
        cloudCenterOffsetRef.current.x,
        currentStateRef.current === "blue_cloud" ? avgHandX * 0.28 : 0,
        0.07
      );
      cloudCenterOffsetRef.current.y = THREE.MathUtils.lerp(
        cloudCenterOffsetRef.current.y,
        currentStateRef.current === "blue_cloud" ? avgHandY * 0.25 : 0,
        0.07
      );

      const state = currentStateRef.current;
      const isReforming = state === "lily" && sequencePhaseRef.current === "reforming";
      const targetEnergy =
        state === "lily"
          ? isReforming
            ? 0.55
            : 0.1
          : state === "scatter"
            ? 0.92
            : state === "blue_cloud"
              ? 0.65
              : 1.0;
      energyRef.current = THREE.MathUtils.lerp(energyRef.current, targetEnergy, 0.08);
      const targetLightingMix = state === "lily" ? (isReforming ? 0.72 : 1.0) : 0.22;
      lightingMixRef.current = THREE.MathUtils.lerp(lightingMixRef.current, targetLightingMix, 0.08);

      // Update shader uniforms (main 3D-lit sculpture + ambient bokeh + velocity trails)
      material.uniforms.uTime.value = elapsed;
      material.uniforms.uGlowStrength.value = settingsRef.current.glowSize;
      material.uniforms.uEnergy.value = energyRef.current;
      material.uniforms.uLightingMix.value = lightingMixRef.current;

      ambientMat.uniforms.uTime.value = elapsed;
      ambientMat.uniforms.uGlowSize.value = settingsRef.current.glowSize;
      const scatterPal = SCATTER_PALETTES[currentShapeId];
      if (state === "lily") tintTarget.setHex(SHAPE_META_MAP[currentShapeId].ambientTintHex);
      else if (state === "scatter") tintTarget.setRGB(scatterPal.c2[0], scatterPal.c2[1], scatterPal.c2[2]);
      else if (state === "blue_cloud") tintTarget.setHex(0x52dcff);
      else tintTarget.setHex(0xc084fc);
      ambientMat.uniforms.uTintColor.value.lerp(tintTarget, 0.04);

      trailMat.uniforms.uGlowSize.value = settingsRef.current.glowSize;

      // Emit velocity micro-sparks along fingertip/palm path when moving briskly
      for (let h = 0; h < activeHands.length; h++) {
        const hd = activeHands[h];
        const minSpeed = cameraReady ? 3.2 : 4.5;
        if (hd.speed > minSpeed) {
          const speedRatio = Math.min(hd.speed / 12.0, 2.2);
          const emitCount = Math.min(
            state === "dispersed" || hd.speed > 10 ? 3 : 2,
            Math.max(1, Math.round(speedRatio))
          );
          const isCool = state === "blue_cloud" || state === "dispersed";
          const em = hd.emitters;
          for (let e = 0; e < em.length; e++) {
            const pt = em[e];
            for (let k = 0; k < emitCount; k++) {
              // Subtle probability thinning on fingertips so trails feel airy & silky
              if (e > 0 && Math.random() > 0.58) continue;
              const mixT = Math.random();
              const sr = isCool
                ? 0.0 * mixT + 0.72 * (1 - mixT)
                : GOLD_R * mixT + ROSE_R * (1 - mixT);
              const sg = isCool
                ? 0.83 * mixT + 0.42 * (1 - mixT)
                : GOLD_G * mixT + ROSE_G * (1 - mixT);
              const sb = isCool
                ? 1.0 * mixT + 1.0 * (1 - mixT)
                : GOLD_B * mixT + ROSE_B * (1 - mixT);
              emitTrailSpark(
                pt.x,
                pt.y,
                pt.z,
                hd.vx,
                hd.vy,
                sr,
                sg,
                sb,
                0.045 + Math.random() * 0.055 * (0.7 + 0.4 * speedRatio)
              );
            }
          }
        }
      }

      // Advance active trail sparks (fade out strictly over 0.6s; skip upload when idle)
      if (trailAnyAlive) {
        const lifeDecay = dt / TRAIL_LIFETIME;
        const sparkDrag = Math.pow(0.92, dt * 60);
        let anyLeft = false;
        for (let i = 0; i < TRAIL_POOL_SIZE; i++) {
          const life = trailLife[i];
          if (life <= 0) continue;
          const nextLife = life - lifeDecay;
          if (nextLife <= 0) {
            trailLife[i] = 0;
            continue;
          }
          anyLeft = true;
          trailLife[i] = nextLife;
          const o = i * 3;
          trailVel[o] *= sparkDrag;
          trailVel[o + 1] *= sparkDrag;
          trailVel[o + 2] *= sparkDrag;
          trailPos[o] += trailVel[o] * dt;
          trailPos[o + 1] += trailVel[o + 1] * dt;
          trailPos[o + 2] += trailVel[o + 2] * dt;
        }
        trailAnyAlive = anyLeft;
        (trailGeom.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
        (trailGeom.getAttribute("aColor") as THREE.BufferAttribute).needsUpdate = true;
        (trailGeom.getAttribute("aSize") as THREE.BufferAttribute).needsUpdate = true;
        (trailGeom.getAttribute("aLife") as THREE.BufferAttribute).needsUpdate = true;
      }

      // Precompute frame-wide active shape transforms + per-model user X/Y orientation offsets
      const userOff = rotOffsetsRef.current[currentShapeId];
      const offXRad = THREE.MathUtils.degToRad(userOff.x);
      const offYRad = THREE.MathUtils.degToRad(userOff.y);
      const baseTiltX = SHAPE_META_MAP[currentShapeId].defaultTiltX;
      const tiltX =
        baseTiltX +
        offXRad +
        (currentShapeId === "lily"
          ? Math.sin(elapsed * 0.48) * 0.10
          : currentShapeId === "butterfly"
            ? Math.sin(elapsed * 0.62) * 0.10
            : Math.sin(elapsed * 0.42) * 0.06);
      const rotY =
        offYRad +
        (currentShapeId === "tree"
          ? elapsed * 0.18
          : currentShapeId === "dragon"
            ? Math.sin(elapsed * 0.36) * 0.48 + elapsed * 0.12
            : elapsed * 0.22 + Math.sin(elapsed * 0.31) * 0.18);
      const rotZ =
        currentShapeId === "dragon"
          ? Math.sin(elapsed * 0.52) * 0.11
          : Math.sin(elapsed * 0.41) * 0.07;
      const cosX = Math.cos(tiltX);
      const sinX = Math.sin(tiltX);
      const cosY = Math.cos(rotY);
      const sinY = Math.sin(rotY);
      const cosZ = Math.cos(rotZ);
      const sinZ = Math.sin(rotZ);
      const breathScale =
        currentShapeId === "tree"
          ? 1.0 + Math.sin(elapsed * 0.7) * 0.018
          : 1.0 + Math.sin(elapsed * 1.15) * 0.045 + Math.sin(elapsed * 0.47) * 0.02;
      const lilyPetalPulse = 1.0 + Math.sin(elapsed * 0.85) * 0.032;
      const dragonWingFlap = Math.sin(elapsed * 2.15) * 0.26;
      const butterflyFlap = Math.sin(elapsed * 3.8) * 0.48;
      const bobY =
        currentShapeId === "tree"
          ? 0.0
          : currentShapeId === "butterfly"
            ? Math.sin(elapsed * 1.65) * 0.18 + 0.05
            : Math.sin(elapsed * 1.05) * 0.12 + 0.06;

      // Update minimalist 3D wireframe bounding cube transform (subtle transparency so models shine clearly)
      cubeGroup.visible = settingsRef.current.showWireframeCube;
      cubeGroup.position.set(curC.x, curC.y + bobY * 0.4, curC.z);
      cubeGroup.rotation.set(tiltX * 0.25, rotY * 0.45, rotZ * 0.35);
      cubeGroup.scale.setScalar(cubeScale);
      const targetLineOpacity = rightNow ? 0.48 : state === "scatter" ? 0.34 : 0.21;
      cubeLineMat.opacity += (targetLineOpacity - cubeLineMat.opacity) * 0.08;
      cornerSphereMat.opacity = Math.min(1, cubeLineMat.opacity + 0.55);
      cornerGlowMat.opacity = Math.min(0.85, cubeLineMat.opacity + 0.35);

      // Sync solid .glb anchor 1:1 with the wireframe cube & particle transforms
      solidAnchor.position.set(curC.x, curC.y + bobY, curC.z);
      solidAnchor.rotation.set(tiltX, -rotY, rotZ, "ZXY");
      solidAnchor.scale.setScalar(cubeScale * breathScale);

      // Sync uNormalRot matrix with exact R_z(rotZ) * R_x(tiltX) * R_y(-rotY) vertex transform
      tempEuler.set(tiltX, -rotY, rotZ, "ZXY");
      tempQuat.setFromEuler(tempEuler);
      tempMat4.makeRotationFromQuaternion(tempQuat);
      normalRotMatrix.setFromMatrix4(tempMat4);

      // --- Hybrid Solid Mesh ↔ Particle Cloud Cross-Fade ---
      const hasSolidMesh = Boolean(activeShape.solidGroup && activeShape.solidMaterials?.length);
      const isNowScattering = state === "scatter" || state === "dispersed";

      // On the exact frame scatter begins while solid mesh was visible, snap particles onto the exact
      // rotated solid silhouette so the explosion bursts straight out of the crisp 3D object!
      if (isNowScattering && !prevScatterFrame && particleOpacity < 0.25) {
        const sp = activeShape.positions;
        const sc = activeShape.colors;
        for (let i = 0; i < count; i++) {
          const o = i * 3;
          const sx = sp[o] * cubeScale * breathScale;
          const sy = sp[o + 1] * cubeScale * breathScale;
          const sz = sp[o + 2] * cubeScale * breathScale;
          const ry1 = sx * cosY - sz * sinY;
          const rz1 = sx * sinY + sz * cosY;
          const ry2 = sy * cosX - rz1 * sinX;
          const rz2 = sy * sinX + rz1 * cosX;
          positions[o] = curC.x + ry1 * cosZ - ry2 * sinZ;
          positions[o + 1] = curC.y + ry1 * sinZ + ry2 * cosZ + bobY;
          positions[o + 2] = curC.z + rz2;
          colors[o] = sc[o];
          colors[o + 1] = sc[o + 1];
          colors[o + 2] = sc[o + 2];
        }
      }
      prevScatterFrame = isNowScattering;

      let targetSolidOpacity = 0.0;
      let targetParticleOpacity = 1.0;
      let solidFadeSpeed = 14.0;
      let particleFadeSpeed = 12.0;

      if (state === "lily" && hasSolidMesh) {
        if (isReforming) {
          // Measure real particle convergence on a tiny 80-point stride (~85% settled = fade solid in!)
          const stride = Math.max(1, Math.floor(count / 80));
          let distSum = 0;
          let samples = 0;
          const sp = activeShape.positions;
          for (let i = 0; i < count; i += stride) {
            const o = i * 3;
            const sx = sp[o] * cubeScale * breathScale;
            const sy = sp[o + 1] * cubeScale * breathScale;
            const sz = sp[o + 2] * cubeScale * breathScale;
            const ry1 = sx * cosY - sz * sinY;
            const rz1 = sx * sinY + sz * cosY;
            const ry2 = sy * cosX - rz1 * sinX;
            const rz2 = sy * sinX + rz1 * cosX;
            const tx0 = curC.x + ry1 * cosZ - ry2 * sinZ;
            const ty0 = curC.y + ry1 * sinZ + ry2 * cosZ + bobY;
            const tz0 = curC.z + rz2;
            distSum += Math.hypot(tx0 - positions[o], ty0 - positions[o + 1], tz0 - positions[o + 2]);
            samples++;
          }
          const avgDist = samples > 0 ? distSum / samples : 0;
          const reformElapsed = nowMs - phaseStartedAtRef.current;
          const isSettled = avgDist < cubeScale * 0.14 || reformElapsed > 820;

          if (isSettled) {
            targetSolidOpacity = 1.0;
            targetParticleOpacity = 0.0;
            solidFadeSpeed = 6.8;
            particleFadeSpeed = 7.5;
          } else {
            targetSolidOpacity = 0.0;
            targetParticleOpacity = 1.0;
            solidFadeSpeed = 12.0;
            particleFadeSpeed = 14.0;
          }
        } else {
          // FORMED: crisp solid .glb mesh at 1.0, particles cleanly hidden at 0.0!
          targetSolidOpacity = 1.0;
          targetParticleOpacity = 0.0;
          solidFadeSpeed = 7.5;
          particleFadeSpeed = 9.0;
        }
      } else if (isNowScattering) {
        // SCATTERING: rapidly fade solid mesh out over ~0.2s while particles burst in!
        targetSolidOpacity = 0.0;
        targetParticleOpacity = 1.0;
        solidFadeSpeed = 16.0;
        particleFadeSpeed = 15.0;
      } else {
        targetSolidOpacity = 0.0;
        targetParticleOpacity = 1.0;
      }

      solidOpacity += (targetSolidOpacity - solidOpacity) * (1 - Math.exp(-solidFadeSpeed * dt));
      particleOpacity += (targetParticleOpacity - particleOpacity) * (1 - Math.exp(-particleFadeSpeed * dt));
      if (solidOpacity < 0.01) solidOpacity = 0;
      if (solidOpacity > 0.992) solidOpacity = 1;
      if (particleOpacity < 0.01) particleOpacity = 0;
      if (particleOpacity > 0.992) particleOpacity = 1;

      // Apply opacity & safe depthWrite to active solid .glb materials
      if (activeShape.solidGroup && activeShape.solidMaterials) {
        const showSolid = solidOpacity > 0.012;
        activeShape.solidGroup.visible = showSolid;
        if (showSolid) {
          const mats = activeShape.solidMaterials;
          const dw = solidOpacity > 0.25;
          for (let i = 0; i < mats.length; i++) {
            mats[i].material.opacity = mats[i].baseOpacity * solidOpacity;
            mats[i].material.depthWrite = dw;
          }
        }
      }

      material.uniforms.uGlobalOpacity.value = particleOpacity;
      points.visible = particleOpacity > 0.012;

      // Emit light trailing embers from the vortex (throttled for locked smooth FPS)
      if (state === "scatter" && Math.random() < 0.6) {
        const spPal = SCATTER_PALETTES[currentShapeId];
        for (let e = 0; e < 2; e++) {
          const idx = Math.floor(Math.random() * count);
          const eo = idx * 3;
          const m = Math.random();
          emitTrailSpark(
            positions[eo],
            positions[eo + 1],
            positions[eo + 2],
            velocities[eo] * 0.35,
            velocities[eo + 1] * 0.35,
            spPal.c1[0] * (1 - m) + spPal.c2[0] * m,
            spPal.c1[1] * (1 - m) + spPal.c2[1] * m,
            spPal.c1[2] * (1 - m) + spPal.c2[2] * m,
            0.036 + Math.random() * 0.036
          );
        }
      }

      // Precompute nebula gentle breathing rotation
      const cloudRotY = Math.sin(elapsed * 0.32) * 0.24 + elapsed * 0.06;
      const cosCY = Math.cos(cloudRotY);
      const sinCY = Math.sin(cloudRotY);
      const cloudScale = cloudSpreadScaleRef.current * (cubeScale / SHAPE_DISPLAY_SCALE);
      const cloudOffX = curC.x + cloudCenterOffsetRef.current.x;
      const cloudOffY = curC.y + cloudCenterOffsetRef.current.y;

      // Active model scatter color pair (matches active shape vividly!)
      const sc1 = scatterPal.c1;
      const sc2 = scatterPal.c2;

      // FPS-independent delta-time exponential lerp: snaps cleanly in ~0.8–1.2s even at low FPS!
      const repulseMult = settingsRef.current.repulsionStrength;
      const formSpeed = isReforming ? 6.5 : 4.0;
      const posLerp = 1 - Math.exp(-formSpeed * dt);
      const scatterLerp = 1 - Math.exp(-2.8 * dt);
      const disperseLerp = 1 - Math.exp(-1.35 * dt);
      const colorLerp = 1 - Math.exp(-(state === "lily" ? 7.0 : 5.5) * dt);
      const sizeLerp = 1 - Math.exp(-6.5 * dt);
      const alphaLerp = 1 - Math.exp(-(state === "dispersed" ? 2.6 : 6.0) * dt);

      const shapePos = activeShape.positions;
      const shapeCol = activeShape.colors;
      const shapeSize = activeShape.sizes;
      const phases = activeShape.phases;
      const sDirs = activeShape.scatterDirs;
      const kinds = activeShape.kinds;

      const nebPos = nebula.positions;
      const nebCol = nebula.colors;
      const nebSize = nebula.sizes;

      const numHands = activeHands.length;
      const repulseRadius = 1.95;
      const repulseRadiusSq = repulseRadius * repulseRadius;
      const boundLimit = cubeScale * 1.1;

      const scatterSpinAngle = elapsed * 1.65;
      const cosSwirl = Math.cos(scatterSpinAngle);
      const sinSwirl = Math.sin(scatterSpinAngle);

      // --- 4. Ultra-Fast Delta-Time Lerp Physics (SKIPPED completely when solid .glb is FORMED!) ---
      if (points.visible) {
        for (let i = 0; i < count; i++) {
          const o = i * 3;
          const ph = phases[i];
          const kind = kinds[i];

          let px = positions[o];
          let py = positions[o + 1];
          let pz = positions[o + 2];

          let tx = 0;
          let ty = 0;
          let tz = 0;

          let tR = shapeCol[o];
          let tG = shapeCol[o + 1];
          let tB = shapeCol[o + 2];
          let tSize = shapeSize[i];
          let tAlpha = 0.96;

          if (state === "lily" || state === "scatter") {
            let sx = shapePos[o] * cubeScale * breathScale;
            let sy = shapePos[o + 1] * cubeScale * breathScale;
            let sz = shapePos[o + 2] * cubeScale * breathScale;

            if (activeShape.source !== "custom") {
              if (currentShapeId === "lily" && kind === 0) {
                sx *= lilyPetalPulse;
                sz *= lilyPetalPulse;
              } else if (currentShapeId === "dragon" && (kind === 1 || kind === 2)) {
                const span = Math.abs(shapePos[o]);
                sy += dragonWingFlap * span * span * cubeScale * 0.72;
              } else if (currentShapeId === "butterfly" && (kind === 1 || kind === 2)) {
                const distX = Math.abs(sx);
                sy += Math.sin(butterflyFlap) * distX;
                sx -= Math.sign(sx) * (1 - Math.cos(butterflyFlap)) * distX * 0.55;
              } else if (currentShapeId === "tree" && kind === 1) {
                sx += Math.sin(elapsed * 1.4 + sy * 1.6 + ph * 2.0) * 0.036;
              }
            }

            // Rotate Y -> X tilt -> Z roll, then anchor to Right-Hand cube center
            const ry1 = sx * cosY - sz * sinY;
            const rz1 = sx * sinY + sz * cosY;

            const rx2 = ry1;
            const ry2 = sy * cosX - rz1 * sinX;
            const rz2 = sy * sinX + rz1 * cosX;

            tx = curC.x + rx2 * cosZ - ry2 * sinZ;
            ty = curC.y + rx2 * sinZ + ry2 * cosZ + bobY;
            tz = curC.z + rz2;

            if (state === "scatter") {
              // Fast cohesive 3D vortex orbit inside & slightly outside cube
              const burst = (0.42 + 0.62 * ph) * cubeScale * 0.85;
              const ox = sDirs[o] * burst;
              const oy = sDirs[o + 1] * burst;
              const oz = sDirs[o + 2] * burst;

              const vxRot = ox * cosSwirl - oz * sinSwirl;
              const vzRot = ox * sinSwirl + oz * cosSwirl;
              tx = curC.x + vxRot + oy * 0.25 * sinSwirl;
              ty = curC.y + oy + vxRot * 0.18 * cosSwirl;
              tz = curC.z + vzRot;

              if (Math.abs(tx - curC.x) > boundLimit) tx = curC.x + Math.sign(tx - curC.x) * boundLimit;
              if (Math.abs(ty - curC.y) > boundLimit) ty = curC.y + Math.sign(ty - curC.y) * boundLimit;
              if (Math.abs(tz - curC.z) > boundLimit) tz = curC.z + Math.sign(tz - curC.z) * boundLimit;

              const palMix = ph;
              tR = sc1[0] * (1 - palMix) + sc2[0] * palMix;
              tG = sc1[1] * (1 - palMix) + sc2[1] * palMix;
              tB = sc1[2] * (1 - palMix) + sc2[2] * palMix;
              tSize = shapeSize[i] * 1.15;
              tAlpha = 0.94;

              px += (tx - px) * scatterLerp;
              py += (ty - py) * scatterLerp;
              pz += (tz - pz) * scatterLerp;
            } else {
              // Dynamic fast spiral stream snap on REFORMING (speed=6.5) / smooth FORMED (speed=4.0)
              let dx = tx - px;
              let dy = ty - py;
              let dz = tz - pz;

              if (isReforming) {
                const swirlAmt = Math.min(Math.abs(dx) + Math.abs(dz), 2.2) * 0.32 * posLerp;
                px += -dz * swirlAmt;
                pz += dx * swirlAmt;
                dx = tx - px;
                dz = tz - pz;
              }

              px += dx * posLerp;
              py += dy * posLerp;
              pz += dz * posLerp;
            }
          } else if (state === "blue_cloud") {
            const nx = nebPos[o] * cloudScale;
            const ny = nebPos[o + 1] * (0.92 + (cloudScale - 1) * 0.25);
            const nz = nebPos[o + 2] * (0.95 + (cloudScale - 1) * 0.25);

            const rx = nx * cosCY - nz * sinCY;
            const rz = nx * sinCY + nz * cosCY;
            tx = rx + cloudOffX;
            ty = ny + Math.sin(nx + elapsed * 1.5) * 0.14 + cloudOffY;
            tz = rz;

            px += (tx - px) * posLerp;
            py += (ty - py) * posLerp;
            pz += (tz - pz) * posLerp;

            tR = nebCol[o];
            tG = nebCol[o + 1];
            tB = nebCol[o + 2];
            tSize = nebSize[i] * 42.0;
            tAlpha = 0.92;
          } else {
            tx = disperseTargets[o];
            ty = disperseTargets[o + 1];
            tz = disperseTargets[o + 2];

            px += (tx - px) * disperseLerp;
            py += (ty - py) * disperseLerp;
            pz += (tz - pz) * disperseLerp;

            tR = nebCol[o] * (1 - ph * 0.4) + GOLD_R * (ph * 0.4);
            tG = nebCol[o + 1] * (1 - ph * 0.3) + GOLD_G * (ph * 0.3);
            tB = nebCol[o + 2] * (1 - ph * 0.2) + 1.0 * (ph * 0.2);
            tSize = nebSize[i] * 32.0;

            const sinceDisperse = (nowMs - dispersedAtRef.current) / 1000;
            tAlpha = Math.max(0.18, 0.85 - sinceDisperse * 0.26);
          }

          if (numHands > 0 && state !== "dispersed") {
            for (let h = 0; h < numHands; h++) {
              const hd = activeHands[h];
              const dx = px - hd.x;
              const dy = py - hd.y;
              const dz = pz - hd.z;
              const distSq = dx * dx + dy * dy + dz * dz;
              if (distSq < repulseRadiusSq && distSq > 0.001) {
                const falloff = 1 - distSq / repulseRadiusSq;
                const push = falloff * (hd.isPinch ? 0.08 : 0.28) * repulseMult;
                px += dx * push * dt * 8.0;
                py += dy * push * dt * 8.0;
                pz += dz * push * dt * 5.0;
              }
            }
          }

          positions[o] = px;
          positions[o + 1] = py;
          positions[o + 2] = pz;

          colors[o] += (tR - colors[o]) * colorLerp;
          colors[o + 1] += (tG - colors[o + 1]) * colorLerp;
          colors[o + 2] += (tB - colors[o + 2]) * colorLerp;

          sizes[i] += (tSize - sizes[i]) * sizeLerp;
          alphas[i] += (tAlpha - alphas[i]) * alphaLerp;
        }

        // Mark dynamic GPU attributes dirty ONLY while particle cloud is visible
        (geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
        (geometry.getAttribute("aColor") as THREE.BufferAttribute).needsUpdate = true;
        (geometry.getAttribute("aSize") as THREE.BufferAttribute).needsUpdate = true;
        (geometry.getAttribute("aAlpha") as THREE.BufferAttribute).needsUpdate = true;
      }

      renderer.render(scene, camera);
    };

    const latestHandsRef: {
      hands: TrackedHand[];
      dualSpread: boolean;
      dualSpreadDist: number;
      updatedAt: number;
    } = {
      hands: [],
      dualSpread: false,
      dualSpreadDist: 0,
      updatedAt: 0,
    };

    rafId = requestAnimationFrame(animate);

    // --- Clean Unmount Cleanup ---
    return () => {
      isMounted = false;
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", handleResize);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("dblclick", onDoubleClick);
      canvas.removeEventListener("wheel", onWheel);

      if (mediaStream) {
        mediaStream.getTracks().forEach((track) => track.stop());
        mediaStream = null;
      }
      if (video) {
        video.srcObject = null;
      }
      if (handTracker) {
        handTracker.dispose();
        handTracker = null;
      }
      disposeAllSolidGroups();
      geometry.dispose();
      material.dispose();
      ambientGeom.dispose();
      ambientMat.dispose();
      trailGeom.dispose();
      trailMat.dispose();
      boxGeom.dispose();
      edgesGeom.dispose();
      cubeLineMat.dispose();
      cornerSphereGeom.dispose();
      cornerSphereMat.dispose();
      cornerGlowMat.dispose();
      spriteTexture.dispose();
      renderer.dispose();
      rebuildGeometryRef.current = null;
      selectShapeRef.current = null;
      loadCustomFileRef.current = null;
    };
  }, [cameraAttempt, setMorphState, setPhase, triggerPreviewState]);

  const shapeMeta = SHAPE_META_MAP[activeShapeId];
  const displayPhaseLabel =
    activeState === "blue_cloud"
      ? "Blue Cloud"
      : activeState === "dispersed"
        ? "Dispersed"
        : activeState === "scatter" || sequencePhase === "scattering"
          ? "Scattering"
          : sequencePhase === "reforming"
            ? "Reforming"
            : "Formed";
  const phaseColor =
    displayPhaseLabel === "Scattering"
      ? "#FFD700"
      : displayPhaseLabel === "Reforming"
        ? "#A5F3FC"
        : displayPhaseLabel === "Blue Cloud"
          ? "#00D4FF"
          : displayPhaseLabel === "Dispersed"
            ? "#A855F7"
            : shapeMeta.accentHex;

  return (
    <div
      ref={containerRef}
      className="relative h-screen w-screen overflow-hidden bg-[#05030a]"
    >
      {/* Mirrored full-screen live webcam feed (natural bright room by default) */}
      <video
        ref={videoRef}
        playsInline
        muted
        autoPlay
        style={{
          filter: `brightness(${bgDimmer}) contrast(1) saturate(1)`,
        }}
        className={`absolute inset-0 h-full w-full object-cover transition-opacity duration-700 ${
          inputMode === "camera" ? "opacity-100" : "opacity-0"
        } ${mirrorCamera ? "-scale-x-100" : ""}`}
      />

      {/* Fallback atmospheric gradient backdrop when camera is unavailable */}
      {inputMode !== "camera" && (
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(circle at 50% 48%, rgba(48, 16, 62, 0.58) 0%, rgba(12, 8, 26, 0.94) 55%, #040208 100%)",
          }}
        />
      )}

      {/* Transparent WebGL particle canvas */}
      <canvas
        ref={canvasRef}
        className="absolute inset-0 h-full w-full cursor-crosshair"
      />

      {/* All UI overlays hidden instantly in Clean Record Mode (R) */}
      {!cleanRecordMode && (
        <>
          {/* Minimal bottom-left glassmorphic HUD pill: Active Model + Sequence Phase + FPS */}
          <div className="pointer-events-none fixed bottom-5 left-5 z-20 flex items-center gap-3 rounded-full border border-white/15 bg-black/40 px-4 py-2 text-xs font-medium tracking-wide text-white/95 shadow-lg backdrop-blur-md">
            <span className="flex items-center gap-2">
              <span
                className="h-2 w-2 rounded-full transition-colors duration-300"
                style={{
                  backgroundColor: shapeMeta.accentHex,
                  boxShadow: shapeMeta.glowShadow,
                }}
              />
              <span className="uppercase tracking-[0.12em]">
                {shapeMeta.label}
              </span>
            </span>

            <span className="h-3.5 w-px bg-white/15" />

            <span
              className="text-[11px] uppercase tracking-[0.1em] transition-colors duration-300"
              style={{ color: phaseColor }}
            >
              {displayPhaseLabel}
            </span>

            {autoCycle && (
              <>
                <span className="h-3.5 w-px bg-white/15" />
                <span className="rounded bg-emerald-400/20 px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider text-emerald-300">
                  AUTO
                </span>
              </>
            )}

            <span className="h-3.5 w-px bg-white/15" />

            <span className="font-mono text-[11px] text-white/75 tabular-nums">
              {fps} FPS
            </span>

            <span className="h-3.5 w-px bg-white/15" />

            <span className="flex items-center gap-1.5 text-[11px] text-white/70">
              {inputMode === "camera" ? (
                <>
                  <Camera className="h-3.5 w-3.5 text-emerald-300/90" />
                  <span
                    className={`font-mono text-[10px] transition ${
                      leftHandDetected ? "text-amber-300" : "text-white/30"
                    }`}
                  >
                    L
                  </span>
                  <span
                    className={`font-mono text-[10px] transition ${
                      rightHandDetected ? "text-white" : "text-white/30"
                    }`}
                  >
                    R
                  </span>
                </>
              ) : inputMode === "pointer" ? (
                <MousePointer2 className="h-3.5 w-3.5 text-pink-300/90" />
              ) : (
                <span className="h-2 w-2 animate-pulse rounded-full bg-white/60" />
              )}
            </span>
          </div>

          {/* Minimal bottom-right icon triggers (Controls H / Clean Record R) */}
          <div className="fixed bottom-5 right-5 z-20 flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setCleanRecordMode(true);
                setDrawerOpen(false);
              }}
              title="Clean Record Mode (R)"
              className="flex h-9 w-9 items-center justify-center rounded-full border border-white/15 bg-black/40 text-white/80 shadow-lg backdrop-blur-md transition hover:border-white/30 hover:bg-white/10 hover:text-white"
            >
              <EyeOff className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setDrawerOpen((prev) => !prev)}
              title="Controls (H)"
              className={`flex h-9 w-9 items-center justify-center rounded-full border shadow-lg backdrop-blur-md transition ${
                drawerOpen
                  ? "border-pink-400/60 bg-pink-500/20 text-white"
                  : "border-white/15 bg-black/40 text-white/80 hover:border-white/30 hover:bg-white/10 hover:text-white"
              }`}
            >
              {drawerOpen ? (
                <X className="h-4 w-4" />
              ) : (
                <SlidersHorizontal className="h-4 w-4" />
              )}
            </button>
          </div>

          {/* Compact collapsible controls drawer (hidden by default) */}
          {drawerOpen && (
            <aside className="fixed bottom-16 right-5 z-30 w-72 rounded-2xl border border-white/15 bg-black/55 p-4 text-xs text-white/90 shadow-2xl backdrop-blur-xl">
              <div className="mb-3 flex items-center justify-between border-b border-white/10 pb-2.5">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-3.5 w-3.5 text-pink-400" />
                  <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-white/90">
                    Controls
                  </span>
                </div>
                <span className="font-mono text-[10px] text-white/45">
                  H · Menu &nbsp;|&nbsp; R · Record
                </span>
              </div>

              {/* Camera fallback banner */}
              {cameraError && (
                <div className="mb-3 flex items-center justify-between gap-2 rounded-lg border border-pink-400/25 bg-pink-500/10 px-2.5 py-1.5 text-[10px] text-pink-100/90">
                  <span className="flex items-center gap-1.5 leading-tight">
                    <CameraOff className="h-3 w-3 shrink-0 text-pink-300" />
                    {cameraError}
                  </span>
                  <button
                    type="button"
                    onClick={() => setCameraAttempt((n) => n + 1)}
                    className="shrink-0 rounded border border-white/20 px-1.5 py-0.5 text-[10px] font-medium hover:bg-white/10"
                  >
                    Retry
                  </button>
                </div>
              )}

              {/* Sliders */}
              <div className="space-y-3">
                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-white/75">Point Density</span>
                    <span className="font-mono text-white/95 tabular-nums">
                      {particleCount.toLocaleString()}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={8000}
                    max={30000}
                    step={1000}
                    value={particleCount}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setParticleCount(val);
                      rebuildGeometryRef.current?.(val);
                    }}
                    className="hud-slider"
                  />
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-white/75">Background Dimmer</span>
                    <span className="font-mono text-white/95 tabular-nums">
                      {Math.round(bgDimmer * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={1.0}
                    step={0.05}
                    value={bgDimmer}
                    onChange={(e) => setBgDimmer(Number(e.target.value))}
                    className="hud-slider"
                  />
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-white/75">Repulsion Strength</span>
                    <span className="font-mono text-white/95 tabular-nums">
                      {repulsionStrength.toFixed(2)}×
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.4}
                    step={0.05}
                    value={repulsionStrength}
                    onChange={(e) => setRepulsionStrength(Number(e.target.value))}
                    className="hud-slider"
                  />
                </div>

                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-white/75">Bloom / Glow Strength</span>
                    <span className="font-mono text-white/95 tabular-nums">
                      {glowSize.toFixed(2)}×
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.2}
                    step={0.05}
                    value={glowSize}
                    onChange={(e) => setGlowSize(Number(e.target.value))}
                    className="hud-slider"
                  />
                </div>

                {/* Mirror camera toggle */}
                <div className="flex items-center justify-between pt-0.5">
                  <span className="text-[11px] text-white/75">Mirror Camera</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={mirrorCamera}
                    onClick={() => setMirrorCamera((m) => !m)}
                    className={`relative h-5 w-9 rounded-full border transition ${
                      mirrorCamera
                        ? "border-pink-400/60 bg-pink-500/45"
                        : "border-white/20 bg-white/10"
                    }`}
                  >
                    <span
                      className={`absolute top-0.5 left-0.5 h-3.5 w-3.5 rounded-full bg-white shadow transition-transform duration-150 ${
                        mirrorCamera ? "translate-x-4" : "translate-x-0"
                      }`}
                    />
                  </button>
                </div>

                {/* Wireframe cube toggle */}
                <div className="flex items-center justify-between">
                  <span className="text-[11px] text-white/75">Wireframe Cube</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={showWireframeCube}
                    onClick={() => setShowWireframeCube((v) => !v)}
                    className={`relative h-5 w-9 rounded-full border transition ${
                      showWireframeCube
                        ? "border-white/60 bg-white/30"
                        : "border-white/20 bg-white/10"
                    }`}
                  >
                    <span
                      className={`absolute top-0.5 left-0.5 h-3.5 w-3.5 rounded-full bg-white shadow transition-transform duration-150 ${
                        showWireframeCube ? "translate-x-4" : "translate-x-0"
                      }`}
                    />
                  </button>
                </div>

                {/* Sequence Manager: Auto-Cycle Toggle (A) + Hold Interval Slider (2s-8s) */}
                <div className="space-y-2 border-t border-white/10 pt-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] text-white/80">
                      Auto-Cycle Sequence{" "}
                      <span className="font-mono text-[9px] text-white/40">(A)</span>
                    </span>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={autoCycle}
                      onClick={toggleAutoCycle}
                      className={`relative h-5 w-9 rounded-full border transition ${
                        autoCycle
                          ? "border-emerald-400/60 bg-emerald-500/40"
                          : "border-white/20 bg-white/10"
                      }`}
                    >
                      <span
                        className={`absolute top-0.5 left-0.5 h-3.5 w-3.5 rounded-full bg-white shadow transition-transform duration-150 ${
                          autoCycle ? "translate-x-4" : "translate-x-0"
                        }`}
                      />
                    </button>
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-[11px]">
                      <span className="text-white/65">Hold Interval</span>
                      <span className="font-mono text-white/90 tabular-nums">
                        {cycleIntervalSec.toFixed(1)}s
                      </span>
                    </div>
                    <input
                      type="range"
                      min={2}
                      max={8}
                      step={0.5}
                      value={cycleIntervalSec}
                      onChange={(e) => setCycleIntervalSec(Number(e.target.value))}
                      className="hud-slider"
                    />
                  </div>
                  <div className="text-[9px] tracking-wide text-white/40">
                    Lily → Dragon → Butterfly → Tree → Lily
                  </div>
                </div>
              </div>

              {/* Shape Selector (keys 1-4) */}
              <div className="mb-3.5 border-b border-white/10 pb-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-[10px] font-medium uppercase tracking-[0.12em] text-white/50">
                    3D Shape (1–4)
                  </span>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    title="Load custom .glb / .obj model via MeshSurfaceSampler"
                    className="flex items-center gap-1 rounded border border-white/15 bg-white/5 px-1.5 py-0.5 text-[10px] text-white/75 transition hover:bg-white/15 hover:text-white"
                  >
                    <Upload className="h-2.5 w-2.5" />
                    .glb/.obj
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".glb,.gltf,.obj"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) loadCustomFileRef.current?.(file);
                      e.target.value = "";
                    }}
                  />
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {SHAPE_LIST.map((sh) => {
                    const selected = activeShapeId === sh.id;
                    return (
                      <button
                        key={sh.id}
                        type="button"
                        onClick={() => handleSelectShape(sh.id)}
                        className={`flex items-center justify-between rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                          selected
                            ? "border-white/40 bg-white/15 text-white shadow-sm"
                            : "border-white/10 bg-white/5 text-white/70 hover:bg-white/10 hover:text-white"
                        }`}
                      >
                        <span className="flex items-center gap-1.5">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{
                              backgroundColor: sh.accentHex,
                              boxShadow: selected ? sh.glowShadow : "none",
                            }}
                          />
                          {sh.label}
                        </span>
                        <span className="font-mono text-[9px] text-white/40">
                          {sh.hotkey}
                        </span>
                      </button>
                    );
                  })}
                </div>
                {(loadingModelLabel || customModelNotice) && (
                  <div className="mt-1.5 truncate text-[10px] text-cyan-200/85">
                    {loadingModelLabel ?? customModelNotice}
                  </div>
                )}

                {/* Quick X / Y Orientation Controls for active .glb model */}
                <div className="mt-2.5 space-y-1.5 border-t border-white/10 pt-2">
                  <div className="flex items-center justify-between text-[10px] text-white/60">
                    <span>Model Orientation</span>
                    <button
                      type="button"
                      onClick={() =>
                        setRotOffsets((prev) => ({
                          ...prev,
                          [activeShapeId]: { x: 0, y: 0 },
                        }))
                      }
                      className="text-[9px] text-white/50 underline-offset-2 hover:text-white hover:underline"
                    >
                      Reset
                    </button>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="w-4 font-mono text-[10px] text-white/65">X</span>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      step={5}
                      value={rotOffsets[activeShapeId].x}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setRotOffsets((prev) => ({
                          ...prev,
                          [activeShapeId]: { ...prev[activeShapeId], x: val },
                        }));
                      }}
                      className="hud-slider"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        setRotOffsets((prev) => ({
                          ...prev,
                          [activeShapeId]: {
                            ...prev[activeShapeId],
                            x: ((prev[activeShapeId].x + 90 + 180) % 360) - 180,
                          },
                        }))
                      }
                      className="shrink-0 rounded border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono text-[9px] text-white/80 hover:bg-white/15"
                    >
                      +90°
                    </button>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="w-4 font-mono text-[10px] text-white/65">Y</span>
                    <input
                      type="range"
                      min={-180}
                      max={180}
                      step={5}
                      value={rotOffsets[activeShapeId].y}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setRotOffsets((prev) => ({
                          ...prev,
                          [activeShapeId]: { ...prev[activeShapeId], y: val },
                        }));
                      }}
                      className="hud-slider"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        setRotOffsets((prev) => ({
                          ...prev,
                          [activeShapeId]: {
                            ...prev[activeShapeId],
                            y: ((prev[activeShapeId].y + 90 + 180) % 360) - 180,
                          },
                        }))
                      }
                      className="shrink-0 rounded border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono text-[9px] text-white/80 hover:bg-white/15"
                    >
                      +90°
                    </button>
                  </div>
                </div>
              </div>

              {/* Manual state preview buttons */}
              <div className="mt-4 border-t border-white/10 pt-3">
                <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.12em] text-white/50">
                  Preview States
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    onClick={() => triggerPreviewState("lily")}
                    className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                      activeState === "lily"
                        ? "border-pink-400/70 bg-pink-500/25 text-pink-100"
                        : "border-white/10 bg-white/5 text-white/75 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    {shapeMeta.label}
                  </button>
                  <button
                    type="button"
                    onClick={() => triggerPreviewState("scatter")}
                    className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                      activeState === "scatter"
                        ? "border-amber-300/70 bg-amber-400/25 text-amber-100"
                        : "border-white/10 bg-white/5 text-white/75 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    Scatter
                  </button>
                  <button
                    type="button"
                    onClick={() => triggerPreviewState("blue_cloud")}
                    className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                      activeState === "blue_cloud"
                        ? "border-cyan-400/70 bg-cyan-500/25 text-cyan-100"
                        : "border-white/10 bg-white/5 text-white/75 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    Blue Cloud
                  </button>
                  <button
                    type="button"
                    onClick={() => triggerPreviewState("dispersed")}
                    className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                      activeState === "dispersed"
                        ? "border-violet-400/70 bg-violet-500/25 text-violet-100"
                        : "border-white/10 bg-white/5 text-white/75 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    Disperse
                  </button>
                </div>
                <button
                  type="button"
                  onClick={() => triggerPreviewState("reset")}
                  className="mt-1.5 flex w-full items-center justify-center gap-1.5 rounded-lg border border-white/15 bg-white/5 py-1.5 text-[11px] font-medium text-white/85 transition hover:bg-white/15 hover:text-white"
                >
                  <RotateCcw className="h-3 w-3" />
                  Reset
                </button>
              </div>

              {/* Compact two-hand gesture cheat sheet */}
              <div className="mt-3 space-y-1 border-t border-white/10 pt-2.5 text-[10px] leading-relaxed text-white/55">
                <div>
                  <span className="text-white/90">Right Hand</span> → Palm moves
                  cube · Pinch scales
                </div>
                <div>
                  <span className="text-amber-300/90">Left Open Palm</span> →
                  Scatter swirl inside cube
                </div>
                <div>
                  <span className="text-emerald-300/90">Left Fist</span> →
                  Rebuild next shape (400ms lock)
                </div>
                <div>
                  <span className="text-cyan-300/90">A</span> Auto-Cycle ·{" "}
                  <span className="text-cyan-300/90">Space</span> Scatter/Next
                  · <span className="text-cyan-300/90">R</span> Record
                </div>
              </div>
            </aside>
          )}
        </>
      )}
    </div>
  );
}
