/**
 * High-density volumetric 3D point-cloud models:
 *  - Loads exact .glb models from public/models/ (Tulip.glb, stylized_dragon.glb,
 *    morpho.glb, pine_bonsai_tree.glb) via GLTFLoader + MeshSurfaceSampler.
 *  - Extracts REAL RGB texels from BOTH standard PBR material.map AND legacy
 *    KHR_materials_pbrSpecularGlossiness diffuseTexture (used by Tulip.glb!) on an
 *    offscreen <canvas> with exact UV wrapping & flipY handling.
 *  - Safety saturation guard: if average color saturation < 0.15 (monochrome/white),
 *    automatically paints a vivid per-model height/position color gradient.
 *  - Auto-centers via THREE.Box3 and fits strictly inside [-0.85, 0.85].
 */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { MeshSurfaceSampler } from "three/examples/jsm/math/MeshSurfaceSampler.js";

export type ShapeId = "lily" | "dragon" | "butterfly" | "tree";

export interface ShapeMetadata {
  id: ShapeId;
  label: string;
  accentHex: string;
  glowShadow: string;
  ambientTintHex: number;
  defaultTiltX: number;
  hotkey: string;
  modelUrl: string;
}

export const SHAPE_LIST: ShapeMetadata[] = [
  {
    id: "lily",
    label: "Flower",
    accentHex: "#FF4D94",
    glowShadow: "0 0 10px rgba(255, 77, 148, 0.9)",
    ambientTintHex: 0xffb3d9,
    defaultTiltX: 0.2,
    hotkey: "1",
    modelUrl: "/models/Tulip.glb",
  },
  {
    id: "dragon",
    label: "Dragon",
    accentHex: "#D90429",
    glowShadow: "0 0 10px rgba(217, 4, 41, 0.9)",
    ambientTintHex: 0xff4d00,
    defaultTiltX: 0.14,
    hotkey: "2",
    modelUrl: "/models/stylized_dragon.glb",
  },
  {
    id: "butterfly",
    label: "Butterfly",
    accentHex: "#00B4D8",
    glowShadow: "0 0 10px rgba(0, 180, 216, 0.9)",
    ambientTintHex: 0x00b4d8,
    defaultTiltX: 0.08,
    hotkey: "3",
    modelUrl: "/models/morpho.glb",
  },
  {
    id: "tree",
    label: "Tree",
    accentHex: "#74C69D",
    glowShadow: "0 0 10px rgba(116, 198, 157, 0.9)",
    ambientTintHex: 0x74c69d,
    defaultTiltX: 0.12,
    hotkey: "4",
    modelUrl: "/models/pine_bonsai_tree.glb",
  },
];

export const SHAPE_META_MAP: Record<ShapeId, ShapeMetadata> = {
  lily: SHAPE_LIST[0],
  dragon: SHAPE_LIST[1],
  butterfly: SHAPE_LIST[2],
  tree: SHAPE_LIST[3],
};

export interface SolidMaterialRef {
  material: THREE.Material & { opacity: number; transparent: boolean; depthWrite: boolean };
  baseOpacity: number;
}

export interface NormalizedShapeData {
  id: ShapeId;
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  sizes: Float32Array;
  density: Float32Array;
  phases: Float32Array;
  scatterDirs: Float32Array;
  kinds: Uint8Array;
  source: "procedural" | "custom";
  /** Solid normalized THREE.Group matching particle positions, scale & orientation 1:1 */
  solidGroup?: THREE.Group;
  /** Flat list of cloned mesh materials for zero-traversal opacity cross-fading */
  solidMaterials?: SolidMaterialRef[];
  /** Optional canvas texture created for legacy spec-gloss GLB models (e.g., Tulip.glb) */
  extraTextures?: THREE.Texture[];
}

function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function hexToRgb(hex: number): [number, number, number] {
  return [
    ((hex >> 16) & 255) / 255,
    ((hex >> 8) & 255) / 255,
    (hex & 255) / 255,
  ];
}

/** HSV-safe saturation lift without blowing bright colors out to pure white */
function boostSaturation(
  r: number,
  g: number,
  b: number,
  satMult = 1.22,
  brightMult = 1.04
): [number, number, number] {
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const sr = lum + (r - lum) * satMult;
  const sg = lum + (g - lum) * satMult;
  const sb = lum + (b - lum) * satMult;
  return [
    clamp01(sr * brightMult),
    clamp01(sg * brightMult),
    clamp01(sb * brightMult),
  ];
}

function colorSaturation(r: number, g: number, b: number): number {
  const mx = Math.max(r, g, b);
  const mn = Math.min(r, g, b);
  return mx < 0.0001 ? 0 : (mx - mn) / mx;
}

function wrapUvCoord(val: number, wrapMode: THREE.Wrapping): number {
  if (wrapMode === THREE.ClampToEdgeWrapping) {
    return clamp01(val);
  }
  if (wrapMode === THREE.MirroredRepeatWrapping) {
    const m = Math.abs(val) % 2;
    return m > 1 ? 2 - m : m;
  }
  const r = val % 1;
  return r < 0 ? r + 1 : r;
}

// --- Signature Rich Per-Model Gradient Palettes ---
const TULIP_PINK = hexToRgb(0xff4d94);
const TULIP_BLUSH = hexToRgb(0xffb3d9);
const TULIP_GOLD = hexToRgb(0xffd166);
const TULIP_TEAL = hexToRgb(0x2ec4b6);
const TULIP_GREEN = hexToRgb(0x2d6a4f);

const DRAGON_CRIMSON = hexToRgb(0xd90429);
const DRAGON_FIRE = hexToRgb(0xff4d00);
const DRAGON_GOLD = hexToRgb(0xffb703);

const MORPHO_CYAN = hexToRgb(0x00b4d8);
const MORPHO_BLUE = hexToRgb(0x0077b6);
const MORPHO_INDIGO = hexToRgb(0x03045e);

const TREE_TRUNK = hexToRgb(0x8d6e63);
const TREE_DEEP = hexToRgb(0x2d6a4f);
const TREE_LIGHT = hexToRgb(0x74c69d);

/**
 * Safety fallback gradient applied ONLY when a model's sampled RGB colors
 * come out mostly monochrome/white (avg saturation < 0.15).
 */
function applyRichFallbackGradient(
  shapeId: ShapeId,
  positions: Float32Array,
  colors: Float32Array
): void {
  const count = positions.length / 3;
  for (let i = 0; i < count; i++) {
    const o = i * 3;
    const x = positions[o];
    const y = positions[o + 1];
    const z = positions[o + 2];
    const h = clamp01((y + 0.85) / 1.7); // 0 = bottom -> 1 = top
    const rad = Math.hypot(x, z);

    let r = 1, g = 1, b = 1;
    if (shapeId === "lily") {
      // Tulip.glb: emerald stem/leaves -> yellow core -> rich pink/magenta petals -> blush tips
      if (h < 0.56) {
        const gt = clamp01(h / 0.56);
        r = lerp(TULIP_GREEN[0], TULIP_TEAL[0], gt * 0.55);
        g = lerp(TULIP_GREEN[1], TULIP_TEAL[1], gt * 0.55);
        b = lerp(TULIP_GREEN[2], TULIP_TEAL[2], gt * 0.55);
      } else if (rad < 0.16 && h < 0.78) {
        r = TULIP_GOLD[0];
        g = TULIP_GOLD[1];
        b = TULIP_GOLD[2];
      } else {
        const pt = clamp01((h - 0.56) / 0.44);
        r = lerp(TULIP_PINK[0], TULIP_BLUSH[0], pt * 0.72);
        g = lerp(TULIP_PINK[1], TULIP_BLUSH[1], pt * 0.72);
        b = lerp(TULIP_PINK[2], TULIP_BLUSH[2], pt * 0.72);
      }
    } else if (shapeId === "dragon") {
      // stylized_dragon.glb: crimson -> fiery red -> bright orange-gold dorsal/head highlights
      const goldHint = clamp01((h - 0.55) * 2.2);
      const wingFire = clamp01(Math.abs(x) * 1.1);
      r = lerp(DRAGON_CRIMSON[0], DRAGON_FIRE[0], wingFire * 0.7);
      g = lerp(DRAGON_CRIMSON[1], DRAGON_FIRE[1], wingFire * 0.7);
      b = lerp(DRAGON_CRIMSON[2], DRAGON_FIRE[2], wingFire * 0.7);
      r = lerp(r, DRAGON_GOLD[0], goldHint * 0.65);
      g = lerp(g, DRAGON_GOLD[1], goldHint * 0.65);
      b = lerp(b, DRAGON_GOLD[2], goldHint * 0.65);
    } else if (shapeId === "butterfly") {
      // morpho.glb: electric cyan-blue interior -> sapphire -> dark indigo borders
      const edge = clamp01(Math.hypot(x, z) / 0.85);
      if (edge > 0.78) {
        const bt = (edge - 0.78) / 0.22;
        r = lerp(MORPHO_BLUE[0], MORPHO_INDIGO[0], bt);
        g = lerp(MORPHO_BLUE[1], MORPHO_INDIGO[1], bt);
        b = lerp(MORPHO_BLUE[2], MORPHO_INDIGO[2], bt);
      } else {
        const ct = clamp01(edge / 0.78);
        r = lerp(MORPHO_CYAN[0], MORPHO_BLUE[0], ct * 0.75);
        g = lerp(MORPHO_CYAN[1], MORPHO_BLUE[1], ct * 0.75);
        b = lerp(MORPHO_CYAN[2], MORPHO_BLUE[2], ct * 0.75);
      }
    } else {
      // pine_bonsai_tree.glb: warm brown/silver trunk -> lush deep-to-bright green canopy
      if (h < 0.42 && rad < 0.28) {
        r = TREE_TRUNK[0];
        g = TREE_TRUNK[1];
        b = TREE_TRUNK[2];
      } else {
        const lt = clamp01((h - 0.35) / 0.65);
        r = lerp(TREE_DEEP[0], TREE_LIGHT[0], lt);
        g = lerp(TREE_DEEP[1], TREE_LIGHT[1], lt);
        b = lerp(TREE_DEEP[2], TREE_LIGHT[2], lt);
      }
    }

    colors[o] = r;
    colors[o + 1] = g;
    colors[o + 2] = b;
  }
}

function normalizeToBounds(
  positions: Float32Array,
  normals: Float32Array,
  scatterDirs: Float32Array,
  rng: () => number,
  targetExtent = 0.85,
  boxOverride?: THREE.Box3
): void {
  const count = positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  if (boxOverride && !boxOverride.isEmpty()) {
    minX = boxOverride.min.x; minY = boxOverride.min.y; minZ = boxOverride.min.z;
    maxX = boxOverride.max.x; maxY = boxOverride.max.y; maxZ = boxOverride.max.z;
  } else {
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      const x = positions[o], y = positions[o + 1], z = positions[o + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const maxSpan = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 0.0001);
  const scale = (targetExtent * 2) / maxSpan;

  for (let i = 0; i < count; i++) {
    const o = i * 3;
    const nx = (positions[o] - cx) * scale;
    const ny = (positions[o + 1] - cy) * scale;
    const nz = (positions[o + 2] - cz) * scale;
    positions[o] = nx; positions[o + 1] = ny; positions[o + 2] = nz;

    const nnx = normals[o], nny = normals[o + 1], nnz = normals[o + 2];
    const nLen = Math.hypot(nnx, nny, nnz);
    if (nLen > 0.0001) {
      normals[o] = nnx / nLen; normals[o + 1] = nny / nLen; normals[o + 2] = nnz / nLen;
    } else {
      const pLen = Math.hypot(nx, ny, nz) || 1;
      normals[o] = nx / pLen; normals[o + 1] = ny / pLen; normals[o + 2] = nz / pLen;
    }

    const len = Math.hypot(nx, ny, nz) + 0.001;
    const rx = nx / len, ry = ny / len, rz = nz / len;
    const sx = -rz * 0.62 + rx * 0.78 + (rng() - 0.5) * 0.3;
    const sy = ry * 0.72 + (rng() - 0.5) * 0.4;
    const sz = rx * 0.62 + rz * 0.78 + (rng() - 0.5) * 0.3;
    const sLen = Math.hypot(sx, sy, sz) || 1;
    scatterDirs[o] = sx / sLen; scatterDirs[o + 1] = sy / sLen; scatterDirs[o + 2] = sz / sLen;
  }
}

interface ExtractedTextureData {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  flipY: boolean;
  wrapS: THREE.Wrapping;
  wrapT: THREE.Wrapping;
  repeatX: number;
  repeatY: number;
  offsetX: number;
  offsetY: number;
}

function drawImageToData(
  img: CanvasImageSource & { width?: number; height?: number },
  flipY: boolean,
  wrapS: THREE.Wrapping = THREE.RepeatWrapping,
  wrapT: THREE.Wrapping = THREE.RepeatWrapping,
  repeatX = 1,
  repeatY = 1,
  offsetX = 0,
  offsetY = 0
): ExtractedTextureData | null {
  try {
    const rawW = Number(img.width || 0);
    const rawH = Number(img.height || 0);
    if (rawW <= 0 || rawH <= 0) return null;

    const maxDim = 1024;
    const scale = Math.min(1, maxDim / Math.max(rawW, rawH));
    const w = Math.max(1, Math.round(rawW * scale));
    const h = Math.max(1, Math.round(rawH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;

    ctx.drawImage(img, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return {
      data: imgData.data,
      width: w,
      height: h,
      flipY,
      wrapS,
      wrapT,
      repeatX,
      repeatY,
      offsetX,
      offsetY,
    };
  } catch {
    return null;
  }
}

function extractTexturePixels(
  texture: THREE.Texture | null | undefined,
  cache: Map<string, ExtractedTextureData | null>
): ExtractedTextureData | null {
  if (!texture || !texture.image) return null;
  const cached = cache.get(texture.uuid);
  if (cached !== undefined) return cached;

  const extracted = drawImageToData(
    texture.image as CanvasImageSource & { width?: number; height?: number },
    texture.flipY,
    texture.wrapS,
    texture.wrapT,
    texture.repeat?.x ?? 1,
    texture.repeat?.y ?? 1,
    texture.offset?.x ?? 0,
    texture.offset?.y ?? 0
  );
  cache.set(texture.uuid, extracted);
  return extracted;
}

/**
 * Extracts legacy KHR_materials_pbrSpecularGlossiness diffuseTexture directly from
 * a GLB ArrayBuffer! (Fixes Tulip.glb and older Sketchfab GLBs that Three.js r150+
 * loads without mat.map.)
 */
async function extractSpecGlossDiffuseFromGlb(
  arrayBuffer: ArrayBuffer
): Promise<ExtractedTextureData | null> {
  try {
    if (arrayBuffer.byteLength < 20) return null;
    const view = new DataView(arrayBuffer);
    const magic = view.getUint32(0, true);
    if (magic !== 0x46546c67) return null; // 'glTF'

    const jsonChunkLen = view.getUint32(12, true);
    const jsonBytes = new Uint8Array(arrayBuffer, 20, jsonChunkLen);
    const json = JSON.parse(new TextDecoder().decode(jsonBytes)) as {
      materials?: Array<{
        extensions?: {
          KHR_materials_pbrSpecularGlossiness?: {
            diffuseTexture?: { index: number };
          };
        };
      }>;
      textures?: Array<{ source?: number }>;
      images?: Array<{ bufferView?: number; mimeType?: string }>;
      bufferViews?: Array<{ byteOffset?: number; byteLength: number }>;
    };

    const matWithExt = json.materials?.find(
      (m) => m.extensions?.KHR_materials_pbrSpecularGlossiness?.diffuseTexture !== undefined
    );
    const texIdx =
      matWithExt?.extensions?.KHR_materials_pbrSpecularGlossiness?.diffuseTexture?.index;
    if (texIdx === undefined) return null;

    const imgIdx = json.textures?.[texIdx]?.source;
    if (imgIdx === undefined) return null;

    const imgDef = json.images?.[imgIdx];
    if (!imgDef || imgDef.bufferView === undefined) return null;

    const bv = json.bufferViews?.[imgDef.bufferView];
    if (!bv) return null;

    const binHeaderOffset = 20 + jsonChunkLen;
    if (binHeaderOffset + 8 > arrayBuffer.byteLength) return null;
    const binStart = binHeaderOffset + 8;
    const byteOffset = bv.byteOffset ?? 0;
    const slice = new Uint8Array(arrayBuffer, binStart + byteOffset, bv.byteLength);
    const blob = new Blob([slice], { type: imgDef.mimeType || "image/png" });

    if (typeof createImageBitmap === "function") {
      const bitmap = await createImageBitmap(blob);
      const data = drawImageToData(bitmap, false);
      bitmap.close?.();
      return data;
    }

    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = reject;
        el.src = url;
      });
      return drawImageToData(img, false);
    } finally {
      URL.revokeObjectURL(url);
    }
  } catch {
    return null;
  }
}

function computeWorldMeshArea(mesh: THREE.Mesh): number {
  const geom = mesh.geometry;
  const posAttr = geom.attributes.position;
  if (!posAttr || posAttr.count < 3) return 0;

  const index = geom.index;
  const faceCount = index ? Math.floor(index.count / 3) : Math.floor(posAttr.count / 3);
  if (faceCount <= 0) return 0;

  const va = new THREE.Vector3();
  const vb = new THREE.Vector3();
  const vc = new THREE.Vector3();
  const tri = new THREE.Triangle();
  const mat = mesh.matrixWorld;
  const stride = faceCount > 25000 ? Math.ceil(faceCount / 15000) : 1;
  let areaSum = 0;

  for (let i = 0; i < faceCount; i += stride) {
    let i0 = i * 3, i1 = i0 + 1, i2 = i0 + 2;
    if (index) {
      i0 = index.getX(i0); i1 = index.getX(i1); i2 = index.getX(i2);
    }
    va.fromBufferAttribute(posAttr, i0).applyMatrix4(mat);
    vb.fromBufferAttribute(posAttr, i1).applyMatrix4(mat);
    vc.fromBufferAttribute(posAttr, i2).applyMatrix4(mat);
    tri.set(va, vb, vc);
    const a = tri.getArea();
    if (Number.isFinite(a)) areaSum += a;
  }

  return areaSum * stride;
}

function sampleObjectToCloud(
  root: THREE.Object3D,
  shapeId: ShapeId,
  count: number,
  specGlossFallbackTex?: ExtractedTextureData | null
): NormalizedShapeData | null {
  root.updateMatrixWorld(true);

  const meshEntries: {
    mesh: THREE.Mesh;
    area: number;
    material: THREE.MeshStandardMaterial | null;
    texData: ExtractedTextureData | null;
    hasUv: boolean;
    hasVertexColor: boolean;
  }[] = [];

  const texCache = new Map<string, ExtractedTextureData | null>();
  const worldBox = new THREE.Box3();
  const tempBox = new THREE.Box3();
  const tempBakeGeoms: THREE.BufferGeometry[] = [];
  const tempBakeVec = new THREE.Vector3();

  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry?.attributes?.position) {
      let sampleMesh: THREE.Mesh = obj;

      // For stylized_dragon.glb (SkinnedMesh), bake the posed skeleton vertices into a
      // temporary sampling mesh & compute the true posed world Box3 so both the solid
      // dragon and its shatter particles sit upright and dead-center inside the cube.
      if (shapeId === "dragon" && obj instanceof THREE.SkinnedMesh && obj.skeleton) {
        obj.skeleton.update();
        const bakedGeom = obj.geometry.clone();
        const posAttr = bakedGeom.getAttribute("position") as THREE.BufferAttribute;
        for (let vi = 0; vi < posAttr.count; vi++) {
          tempBakeVec.fromBufferAttribute(posAttr, vi);
          obj.applyBoneTransform(vi, tempBakeVec);
          posAttr.setXYZ(vi, tempBakeVec.x, tempBakeVec.y, tempBakeVec.z);
        }
        posAttr.needsUpdate = true;
        bakedGeom.computeVertexNormals();
        bakedGeom.computeBoundingBox();

        const bakedMesh = new THREE.Mesh(bakedGeom, obj.material);
        bakedMesh.matrixWorld.copy(obj.matrixWorld);
        sampleMesh = bakedMesh;
        tempBakeGeoms.push(bakedGeom);
      }

      const area = computeWorldMeshArea(sampleMesh);
      if (area <= 0) return;

      const rawMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      const mat =
        rawMat instanceof THREE.MeshStandardMaterial ||
        rawMat instanceof THREE.MeshBasicMaterial ||
        rawMat instanceof THREE.MeshPhongMaterial ||
        rawMat instanceof THREE.MeshLambertMaterial
          ? (rawMat as THREE.MeshStandardMaterial)
          : null;

      let texData = extractTexturePixels(mat?.map ?? null, texCache);
      // Use extracted KHR_materials_pbrSpecularGlossiness diffuseTexture if mat.map is missing!
      if (!texData && specGlossFallbackTex) {
        texData = specGlossFallbackTex;
      }

      const hasUv = Boolean(sampleMesh.geometry.attributes.uv);
      const hasVertexColor = Boolean(sampleMesh.geometry.attributes.color);

      if (!sampleMesh.geometry.attributes.normal) {
        sampleMesh.geometry.computeVertexNormals();
      }
      if (!sampleMesh.geometry.boundingBox) {
        sampleMesh.geometry.computeBoundingBox();
      }
      if (sampleMesh.geometry.boundingBox) {
        tempBox.copy(sampleMesh.geometry.boundingBox).applyMatrix4(sampleMesh.matrixWorld);
        worldBox.union(tempBox);
      }

      meshEntries.push({ mesh: sampleMesh, area, material: mat, texData, hasUv, hasVertexColor });
    }
  });

  if (meshEntries.length === 0) return null;

  const totalArea = meshEntries.reduce((acc, e) => acc + e.area, 0) || 1;
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const density = new Float32Array(count);
  const phases = new Float32Array(count);
  const scatterDirs = new Float32Array(count * 3);
  const kinds = new Uint8Array(count);

  const rng = createRng(42424242);
  const tempPos = new THREE.Vector3();
  const tempNorm = new THREE.Vector3();
  const tempCol = new THREE.Color();
  const tempUv = new THREE.Vector2();
  const normalMat = new THREE.Matrix3();
  const matTint = new THREE.Color();

  const budgets = meshEntries.map((e) =>
    Math.max(1, Math.round((e.area / totalArea) * count))
  );
  const assigned = budgets.reduce((a, b) => a + b, 0);
  let maxIdx = 0;
  for (let i = 1; i < meshEntries.length; i++) {
    if (meshEntries[i].area > meshEntries[maxIdx].area) maxIdx = i;
  }
  budgets[maxIdx] = Math.max(1, budgets[maxIdx] + (count - assigned));

  let ptr = 0;
  let satSum = 0;

  for (let mIdx = 0; mIdx < meshEntries.length; mIdx++) {
    const entry = meshEntries[mIdx];
    const targetSamples = mIdx === meshEntries.length - 1 ? count - ptr : budgets[mIdx];
    if (targetSamples <= 0) continue;

    let sampler: MeshSurfaceSampler;
    try {
      sampler = new MeshSurfaceSampler(entry.mesh).build();
    } catch {
      continue;
    }

    normalMat.getNormalMatrix(entry.mesh.matrixWorld);
    const hasMatColor = Boolean(entry.material && "color" in entry.material && entry.material.color);
    if (hasMatColor && entry.material?.color) {
      matTint.copy(entry.material.color).convertLinearToSRGB();
    } else {
      matTint.setRGB(1, 1, 1);
    }

    const td = entry.texData;

    for (let i = 0; i < targetSamples && ptr < count; i++) {
      sampler.sample(
        tempPos,
        tempNorm,
        entry.hasVertexColor ? tempCol : undefined,
        entry.hasUv && td ? tempUv : undefined
      );

      tempPos.applyMatrix4(entry.mesh.matrixWorld);
      tempNorm.applyMatrix3(normalMat).normalize();

      const o = ptr * 3;
      positions[o] = tempPos.x;
      positions[o + 1] = tempPos.y;
      positions[o + 2] = tempPos.z;
      normals[o] = tempNorm.x;
      normals[o + 1] = tempNorm.y;
      normals[o + 2] = tempNorm.z;

      let r = 1, g = 1, b = 1;

      if (td && entry.hasUv) {
        const rawU = tempUv.x * td.repeatX + td.offsetX;
        const rawV = tempUv.y * td.repeatY + td.offsetY;
        const u = wrapUvCoord(rawU, td.wrapS);
        const v = wrapUvCoord(rawV, td.wrapT);
        const px = Math.min(td.width - 1, Math.max(0, Math.floor(u * (td.width - 1))));
        const py = Math.min(
          td.height - 1,
          Math.max(0, Math.floor((td.flipY ? 1 - v : v) * (td.height - 1)))
        );
        const idx = (py * td.width + px) * 4;
        r = (td.data[idx] / 255) * matTint.r;
        g = (td.data[idx + 1] / 255) * matTint.g;
        b = (td.data[idx + 2] / 255) * matTint.b;
        if (entry.hasVertexColor) {
          r *= tempCol.r; g *= tempCol.g; b *= tempCol.b;
        }
      } else if (entry.hasVertexColor) {
        const srgbCol = tempCol.convertLinearToSRGB();
        r = srgbCol.r * matTint.r;
        g = srgbCol.g * matTint.g;
        b = srgbCol.b * matTint.b;
      } else if (hasMatColor) {
        r = matTint.r; g = matTint.g; b = matTint.b;
      }

      const [br, bg, bb] = boostSaturation(r, g, b, 1.24, 1.05);
      colors[o] = br; colors[o + 1] = bg; colors[o + 2] = bb;
      satSum += colorSaturation(br, bg, bb);

      sizes[ptr] = 2.8 + rng() * 0.7;
      density[ptr] = 0.25 + rng() * 0.4;
      phases[ptr] = rng();
      kinds[ptr] = 0;
      ptr++;
    }
  }

  // Dispose temporary dragon skin-bake clones cleanly
  for (let i = 0; i < tempBakeGeoms.length; i++) {
    tempBakeGeoms[i].dispose();
  }

  if (ptr === 0) return null;

  // Normalize strictly into [-0.85, 0.85] centered inside the right-hand wireframe cube
  normalizeToBounds(positions, normals, scatterDirs, rng, 0.85, worldBox);

  // Hardcode clean upright front-facing orientations for known .glb models:
  // - stylized_dragon.glb: upright in posed skeleton space (no flip needed; eyes +Y=1.33, feet +Y=0.25)
  // - morpho.glb loads pitched flat/sideways -> rotate X by Math.PI/2 so open wings face camera
  // - Tulip.glb & pine_bonsai_tree.glb remain untouched (already upright)
  if (shapeId === "butterfly") {
    for (let i = 0; i < ptr; i++) {
      const o = i * 3;
      const py = positions[o + 1];
      const pz = positions[o + 2];
      positions[o + 1] = -pz;
      positions[o + 2] = py;

      const ny = normals[o + 1];
      const nz = normals[o + 2];
      normals[o + 1] = -nz;
      normals[o + 2] = ny;

      const sy = scatterDirs[o + 1];
      const sz = scatterDirs[o + 2];
      scatterDirs[o + 1] = -sz;
      scatterDirs[o + 2] = sy;
    }
  }

  // Safety fallback: if average saturation < 0.15 (mostly white/monochrome), apply rich gradient
  const avgSaturation = satSum / ptr;
  if (avgSaturation < 0.15) {
    applyRichFallbackGradient(shapeId, positions, colors);
  }

  // --- Build exact 1:1 aligned solid THREE.Group for crisp FORMED rendering ---
  const extraTextures: THREE.Texture[] = [];
  let specGlossCanvasTex: THREE.CanvasTexture | null = null;
  if (specGlossFallbackTex) {
    const texCanvas = document.createElement("canvas");
    texCanvas.width = specGlossFallbackTex.width;
    texCanvas.height = specGlossFallbackTex.height;
    const tCtx = texCanvas.getContext("2d");
    if (tCtx) {
      const idata = new ImageData(
        new Uint8ClampedArray(specGlossFallbackTex.data),
        specGlossFallbackTex.width,
        specGlossFallbackTex.height
      );
      tCtx.putImageData(idata, 0, 0);
      specGlossCanvasTex = new THREE.CanvasTexture(texCanvas);
      specGlossCanvasTex.colorSpace = THREE.SRGBColorSpace;
      specGlossCanvasTex.flipY = specGlossFallbackTex.flipY;
      specGlossCanvasTex.wrapS = THREE.RepeatWrapping;
      specGlossCanvasTex.wrapT = THREE.RepeatWrapping;
      specGlossCanvasTex.needsUpdate = true;
      extraTextures.push(specGlossCanvasTex);
    }
  }

  // Safely clone & enable transparency on every sub-mesh material for smooth cross-fading
  const solidMaterials: SolidMaterialRef[] = [];
  const clonedMatMap = new Map<THREE.Material, THREE.Material>();

  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.material) {
      const applyMatPrep = (orig: THREE.Material): THREE.Material => {
        const cached = clonedMatMap.get(orig);
        if (cached) return cached;

        const cloned = orig.clone() as THREE.Material & {
          opacity: number;
          transparent: boolean;
          depthWrite: boolean;
          side: THREE.Side;
          map?: THREE.Texture | null;
          color?: THREE.Color;
        };
        cloned.transparent = true;
        cloned.depthWrite = true;
        cloned.side = THREE.DoubleSide;

        // Attach extracted legacy spec-gloss texture directly onto Tulip.glb solid mesh!
        if (!cloned.map && specGlossCanvasTex) {
          cloned.map = specGlossCanvasTex;
          if (cloned.color) cloned.color.setRGB(1, 1, 1);
          cloned.needsUpdate = true;
        }

        const baseOpacity = typeof orig.opacity === "number" ? Math.max(0.05, orig.opacity) : 1.0;
        cloned.opacity = baseOpacity;
        solidMaterials.push({ material: cloned, baseOpacity });
        clonedMatMap.set(orig, cloned);
        return cloned;
      };

      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map(applyMatPrep);
      } else {
        obj.material = applyMatPrep(obj.material);
      }
    }
  });

  // Match exact Box3 centering, uniform scaling into [-0.85, 0.85], and upright orientation
  const cx = (worldBox.min.x + worldBox.max.x) * 0.5;
  const cy = (worldBox.min.y + worldBox.max.y) * 0.5;
  const cz = (worldBox.min.z + worldBox.max.z) * 0.5;
  const maxSpan = Math.max(
    worldBox.max.x - worldBox.min.x,
    worldBox.max.y - worldBox.min.y,
    worldBox.max.z - worldBox.min.z,
    0.0001
  );
  const fitScale = (0.85 * 2) / maxSpan;

  const offsetGroup = new THREE.Group();
  offsetGroup.position.set(-cx, -cy, -cz);
  offsetGroup.add(root);

  const scaleGroup = new THREE.Group();
  scaleGroup.scale.setScalar(fitScale);
  scaleGroup.add(offsetGroup);

  const solidGroup = new THREE.Group();
  solidGroup.add(scaleGroup);
  if (shapeId === "butterfly") {
    solidGroup.rotation.x = Math.PI / 2; // exact match: y'=-z, z'=y
  }
  solidGroup.visible = false;

  return {
    id: shapeId,
    positions,
    normals,
    colors,
    sizes,
    density,
    phases,
    scatterDirs,
    kinds,
    source: "custom",
    solidGroup,
    solidMaterials,
    extraTextures,
  };
}

/**
 * Loads the exact .glb model from public/models/ (including legacy spec-gloss PNG
 * extraction for Tulip.glb!) using GLTFLoader.parse + MeshSurfaceSampler.
 */
export async function loadOptionalCustomModel(
  shapeId: ShapeId,
  count: number
): Promise<NormalizedShapeData | null> {
  if (typeof window === "undefined") return null;

  const url = SHAPE_META_MAP[shapeId].modelUrl;
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const arrayBuffer = await res.arrayBuffer();

    // Check for legacy KHR_materials_pbrSpecularGlossiness diffuseTexture (e.g., Tulip.glb)
    const specGlossTex = await extractSpecGlossDiffuseFromGlb(arrayBuffer);

    const loader = new GLTFLoader();
    const gltf = await new Promise<import("three/examples/jsm/loaders/GLTFLoader.js").GLTF>(
      (resolve, reject) => {
        loader.parse(arrayBuffer, "", resolve, reject);
      }
    );

    return sampleObjectToCloud(gltf.scene, shapeId, count, specGlossTex);
  } catch {
    return null;
  }
}

export async function loadCustomModelFromFile(
  file: File,
  shapeId: ShapeId,
  count: number
): Promise<NormalizedShapeData | null> {
  const lower = file.name.toLowerCase();
  if (lower.endsWith(".glb") || lower.endsWith(".gltf")) {
    const arrayBuffer = await file.arrayBuffer();
    const specGlossTex = lower.endsWith(".glb")
      ? await extractSpecGlossDiffuseFromGlb(arrayBuffer)
      : null;
    const loader = new GLTFLoader();
    const gltf = await new Promise<import("three/examples/jsm/loaders/GLTFLoader.js").GLTF>(
      (resolve, reject) => {
        loader.parse(arrayBuffer, "", resolve, reject);
      }
    );
    return sampleObjectToCloud(gltf.scene, shapeId, count, specGlossTex);
  } else if (lower.endsWith(".obj")) {
    const url = URL.createObjectURL(file);
    try {
      const obj = await new OBJLoader().loadAsync(url);
      return sampleObjectToCloud(obj, shapeId, count, null);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  return null;
}

// --- Instant Vivid Procedural Fallbacks (shown on frame 0 while GLBs load) ---

export function generateProceduralShape(
  shapeId: ShapeId,
  count: number
): NormalizedShapeData {
  const rng = createRng(shapeId === "lily" ? 11 : shapeId === "dragon" ? 22 : shapeId === "butterfly" ? 33 : 44);
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const density = new Float32Array(count);
  const phases = new Float32Array(count);
  const scatterDirs = new Float32Array(count * 3);
  const kinds = new Uint8Array(count);

  for (let i = 0; i < count; i++) {
    const o = i * 3;
    if (shapeId === "lily") {
      if (i < count * 0.65) {
        const p = i % 6;
        const az = (p * Math.PI) / 3;
        const u = Math.pow(rng(), 0.8);
        const v = rng() * 2 - 1;
        const r = 0.08 + u * 0.62;
        const w = 0.22 * Math.sin(u * Math.PI) * v;
        positions[o] = r * Math.cos(az) - w * Math.sin(az);
        positions[o + 1] = 0.1 + u * 0.65 - u * u * 0.22;
        positions[o + 2] = r * Math.sin(az) + w * Math.cos(az);
        normals[o] = Math.cos(az); normals[o + 1] = 0.6; normals[o + 2] = Math.sin(az);
      } else {
        const t = rng();
        const ang = rng() * Math.PI * 2;
        positions[o] = Math.cos(ang) * 0.05;
        positions[o + 1] = 0.12 - t * 0.95;
        positions[o + 2] = Math.sin(ang) * 0.05;
        normals[o] = Math.cos(ang); normals[o + 1] = 0; normals[o + 2] = Math.sin(ang);
      }
    } else if (shapeId === "dragon") {
      if (rng() < 0.55) {
        const sign = rng() < 0.5 ? -1 : 1;
        const u = rng(), v = rng();
        positions[o] = sign * (0.1 + u * 0.8);
        positions[o + 1] = Math.sin(u * Math.PI) * 0.35 - v * 0.25;
        positions[o + 2] = 0.2 - v * 0.55;
        normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0.2;
      } else {
        const s = rng(), ang = rng() * Math.PI * 2;
        const rad = lerp(0.03, 0.18, Math.sin(s * Math.PI));
        positions[o] = Math.cos(ang) * rad;
        positions[o + 1] = Math.sin(ang) * rad;
        positions[o + 2] = lerp(-0.85, 0.7, s);
        normals[o] = Math.cos(ang); normals[o + 1] = Math.sin(ang); normals[o + 2] = 0.1;
      }
    } else if (shapeId === "butterfly") {
      const sign = rng() < 0.5 ? -1 : 1;
      const rho = Math.pow(rng(), 0.6);
      const theta = rng() * Math.PI;
      const rad = Math.sin(theta) * 0.82;
      positions[o] = sign * (0.03 + rho * rad * Math.sin(theta));
      positions[o + 1] = 0.14 * rho * rad;
      positions[o + 2] = rho * rad * Math.cos(theta);
      normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0;
    } else {
      if (rng() < 0.28) {
        const t = rng(), ang = rng() * Math.PI * 2;
        const rad = lerp(0.16, 0.07, t);
        positions[o] = Math.cos(ang) * rad;
        positions[o + 1] = lerp(-0.85, 0.22, t);
        positions[o + 2] = Math.sin(ang) * rad;
        normals[o] = Math.cos(ang); normals[o + 1] = 0; normals[o + 2] = Math.sin(ang);
      } else {
        const theta = rng() * Math.PI * 2;
        const phi = Math.acos(2 * rng() - 1);
        const r = Math.pow(rng(), 0.45) * 0.64;
        const dx = Math.sin(phi) * Math.cos(theta);
        const dy = Math.cos(phi);
        const dz = Math.sin(phi) * Math.sin(theta);
        positions[o] = dx * r;
        positions[o + 1] = 0.32 + dy * r * 0.62;
        positions[o + 2] = dz * r;
        normals[o] = dx; normals[o + 1] = dy; normals[o + 2] = dz;
      }
    }
    sizes[i] = 2.9 + rng() * 0.55;
    density[i] = 0.35;
    phases[i] = rng();
    kinds[i] = 0;
  }

  normalizeToBounds(positions, normals, scatterDirs, rng, 0.85);
  if (shapeId === "butterfly") {
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      const py = positions[o + 1];
      const pz = positions[o + 2];
      positions[o + 1] = -pz;
      positions[o + 2] = py;
      const ny = normals[o + 1];
      const nz = normals[o + 2];
      normals[o + 1] = -nz;
      normals[o + 2] = ny;
    }
  }
  applyRichFallbackGradient(shapeId, positions, colors);
  return { id: shapeId, positions, normals, colors, sizes, density, phases, scatterDirs, kinds, source: "procedural" };
}
