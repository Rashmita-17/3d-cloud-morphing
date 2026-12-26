/**
 * Custom GLSL shaders for vivid, saturated 3D-lit point clouds at 50–60 FPS:
 *  - Rich NormalBlending color preservation (no white additive blowout).
 *  - Lightweight wrapped Lambert directional shading + subtle Fresnel rim highlight.
 *  - Soft circular glow sprite sampled from uSpriteTex (zero square edges).
 */

export const particleVertexShader = /* glsl */ `
  attribute vec3 aColor;
  attribute vec3 aNormal;
  attribute float aSize;
  attribute float aDensity;
  attribute float aPhase;
  attribute float aAlpha;

  uniform float uTime;
  uniform float uPixelRatio;
  uniform float uGlowStrength;
  uniform float uEnergy;
  uniform float uLightingMix;
  uniform mat3 uNormalRot;
  uniform vec3 uLightDir;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec3 pos = position;

    // Subtle organic shimmer
    float sparkle = sin(uTime * 2.8 + aPhase * 17.31) * 0.5 + 0.5;
    sparkle *= sparkle;
    float micro = (0.002 + uEnergy * 0.007) * (1.0 - aDensity * 0.4);
    pos.x += sin(uTime * 1.3 + aPhase * 11.7) * micro;
    pos.y += cos(uTime * 1.1 + aPhase * 9.3) * micro;

    // Lightweight 3D directional lighting from top-front using rotated surface normal
    vec3 viewN = normalize(normalMatrix * (uNormalRot * aNormal));
    vec3 L = uLightDir;
    float ndl = dot(viewN, L);
    float diffuse = clamp(ndl * 0.48 + 0.58, 0.34, 1.08);
    float rim = pow(1.0 - clamp(abs(viewN.z), 0.0, 1.0), 2.5);

    // Keep hue deeply saturated (no heavy white specular blowout!)
    vec3 litColor = aColor * diffuse + aColor * rim * (0.28 * uGlowStrength);
    vec3 emissiveColor = aColor * (1.04 + 0.16 * sparkle * uEnergy);
    vColor = clamp(mix(emissiveColor, litColor, uLightingMix), 0.0, 1.0);

    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    float depth = max(-mvPosition.z, 0.9);

    // Larger, crisper point sprites so 12k–16k points read solid, vivid & instantly recognizable
    float densityScale = mix(1.36, 0.98, aDensity);
    float sizePx = aSize * densityScale * (0.9 + 0.32 * uGlowStrength) * (13.4 / depth);
    gl_PointSize = clamp(sizePx * uPixelRatio, 2.4 * uPixelRatio, 18.0 * uPixelRatio);

    gl_Position = projectionMatrix * mvPosition;
    vAlpha = aAlpha;
  }
`;

export const particleFragmentShader = /* glsl */ `
  uniform sampler2D uSpriteTex;
  uniform float uGlowStrength;
  uniform float uGlobalOpacity;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec4 tex = texture2D(uSpriteTex, gl_PointCoord);
    if (tex.a < 0.09) discard;

    // Slight saturated vibrancy boost in the sprite core (NO white washout!)
    float core = smoothstep(0.5, 1.0, tex.a);
    vec3 finalRgb = vColor * (0.94 + core * 0.18 * uGlowStrength);

    float outAlpha = clamp(tex.a * vAlpha * uGlobalOpacity, 0.0, 1.0);
    if (outAlpha < 0.02) discard;
    gl_FragColor = vec4(clamp(finalRgb, 0.0, 1.0), outAlpha);
  }
`;

/**
 * Ambient Floating Bokeh Dust (1,500 GPU-driven particles filling the entire frame).
 */
export const ambientVertexShader = /* glsl */ `
  attribute float aSize;
  attribute float aPhase;
  attribute float aSpeed;
  attribute vec3 aDrift;

  uniform float uTime;
  uniform float uPixelRatio;
  uniform float uGlowSize;
  uniform vec3 uTintColor;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vSoftness;

  void main() {
    vec3 pos = position;
    float t = uTime * aSpeed + aPhase * 6.2831853;

    pos.x += sin(t * 0.42 + aDrift.x * 4.0) * 0.65;
    float wrappedY = mod(pos.y + uTime * 0.11 * (0.45 + aSpeed) + 5.5, 11.0) - 5.5;
    pos.y = wrappedY + cos(t * 0.34 + aDrift.y * 4.0) * 0.45;
    pos.z += sin(t * 0.28 + aDrift.z * 4.0) * 0.45;

    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    float depth = max(-mvPosition.z, 1.2);

    float twinkle = 0.55 + 0.45 * sin(uTime * (0.9 + aSpeed * 1.4) + aPhase * 19.7);
    float sizeFactor = clamp(320.0 / depth, 0.35, 3.4);
    gl_PointSize = clamp(aSize * uPixelRatio * (0.7 + 0.32 * uGlowSize) * sizeFactor * (0.85 + 0.3 * twinkle), 1.5, 42.0 * uPixelRatio);

    gl_Position = projectionMatrix * mvPosition;

    vec3 warmDust = vec3(1.0, 0.94, 0.97);
    vColor = mix(warmDust, uTintColor, 0.42 + 0.28 * sin(aPhase * 11.3));

    float depthFade = smoothstep(14.0, 6.5, depth) * smoothstep(1.2, 4.2, depth);
    vAlpha = (0.08 + 0.14 * twinkle) * (0.45 + 0.55 * depthFade);
    vSoftness = smoothstep(8.5, 3.2, depth);
  }
`;

export const ambientFragmentShader = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;
  varying float vSoftness;

  void main() {
    vec2 uv = gl_PointCoord - vec2(0.5);
    float dist = length(uv);
    if (dist > 0.5) discard;

    float r = dist * 2.0;
    float disc = smoothstep(1.0, 0.35, r);
    float bokehRim = exp(-pow((r - 0.72) / 0.16, 2.0)) * 0.42 * vSoftness;
    float farGlow = exp(-r * r * 5.2) * (1.0 - 0.5 * vSoftness);

    float intensity = (disc * 0.48 + bokehRim + farGlow * 0.72) * smoothstep(1.0, 0.65, r);
    float alpha = intensity * vAlpha;
    if (alpha < 0.004) discard;

    gl_FragColor = vec4(vColor * (0.85 + bokehRim * 0.6), alpha);
  }
`;

/**
 * Hand Velocity Trail Micro-Sparks shader (fade smoothly over 0.6s lifetime).
 */
export const trailVertexShader = /* glsl */ `
  attribute vec3 aColor;
  attribute float aSize;
  attribute float aLife;

  uniform float uPixelRatio;
  uniform float uGlowSize;

  varying vec3 vColor;
  varying float vLife;

  void main() {
    vLife = clamp(aLife, 0.0, 1.0);

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float depth = max(-mvPosition.z, 0.8);

    float lifeScale = smoothstep(0.0, 0.15, vLife) * (0.35 + 0.65 * vLife);
    gl_PointSize = clamp(aSize * uGlowSize * uPixelRatio * lifeScale * (390.0 / depth), 0.0, 48.0 * uPixelRatio);

    if (vLife <= 0.005) {
      gl_PointSize = 0.0;
    }

    gl_Position = projectionMatrix * mvPosition;
    vColor = aColor;
  }
`;

export const trailFragmentShader = /* glsl */ `
  varying vec3 vColor;
  varying float vLife;

  void main() {
    if (vLife <= 0.005) discard;

    vec2 uv = gl_PointCoord - vec2(0.5);
    float dist = length(uv);
    if (dist > 0.5) discard;

    float r = dist * 2.0;
    float core = exp(-r * r * 24.0);
    float ring = exp(-pow((r - 0.30) / 0.14, 2.0)) * 0.25;
    float halo = exp(-r * r * 4.5) * 0.55;
    float fade = smoothstep(1.0, 0.5, r);

    vec3 sparkColor = mix(vColor, vec3(1.0, 0.99, 0.95), core * (0.4 + 0.35 * vLife));
    float intensity = (core + ring + halo) * fade;
    float alpha = intensity * pow(vLife, 1.35) * 0.9;

    if (alpha < 0.006) discard;
    gl_FragColor = vec4(sparkColor * (0.88 + core * 0.65), alpha);
  }
`;
