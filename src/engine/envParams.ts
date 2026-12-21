import type { EnvironmentalParams } from '../types/fireline.ts';

/**
 * Environmental parameter defaults, validation bounds, and derived modifiers
 * used by the probabilistic cellular automata propagation engine.
 */

export const ENV_PARAM_BOUNDS = {
  windDirectionDeg: { min: 0, max: 355, step: 5, unit: '°' },
  windSpeedKmh: { min: 0, max: 80, step: 2, unit: 'km/h' },
  humidityPct: { min: 5, max: 95, step: 1, unit: '%' },
  temperatureC: { min: 10, max: 50, step: 1, unit: '°C' },
  vegetationDensity: { min: 0.1, max: 1.5, step: 0.05, unit: '×' },
  vegetationMoisturePct: { min: 5, max: 80, step: 1, unit: '%' },
  terrainElevationOffsetM: { min: -200, max: 800, step: 25, unit: 'm' },
  terrainSlopeFactor: { min: 0.0, max: 2.5, step: 0.05, unit: '×' },
} as const;

export const DEFAULT_ENV_PARAMS: EnvironmentalParams = {
  windDirectionDeg: 315,        // Blowing FROM NW toward SE
  windSpeedKmh: 28,             // km/h sustained wind
  humidityPct: 24,              // % relative humidity
  temperatureC: 33,             // °C ambient temperature
  vegetationDensity: 1.0,       // baseline canopy/fuel multiplier
  vegetationMoisturePct: 18,    // % baseline vegetation moisture
  terrainElevationOffsetM: 0,   // m added to synthetic procedural terrain elevation (not real DEM data)
  terrainSlopeFactor: 1.15,     // uphill spread acceleration multiplier
};

export function clampEnvironmentalParams(input: Partial<EnvironmentalParams>): EnvironmentalParams {
  const clamp = (val: number | undefined, key: keyof typeof ENV_PARAM_BOUNDS, fallback: number) => {
    if (typeof val !== 'number' || !Number.isFinite(val)) return fallback;
    const b = ENV_PARAM_BOUNDS[key];
    return Math.max(b.min, Math.min(b.max, val));
  };

  return {
    windDirectionDeg: clamp(input.windDirectionDeg, 'windDirectionDeg', DEFAULT_ENV_PARAMS.windDirectionDeg),
    windSpeedKmh: clamp(input.windSpeedKmh, 'windSpeedKmh', DEFAULT_ENV_PARAMS.windSpeedKmh),
    humidityPct: clamp(input.humidityPct, 'humidityPct', DEFAULT_ENV_PARAMS.humidityPct),
    temperatureC: clamp(input.temperatureC, 'temperatureC', DEFAULT_ENV_PARAMS.temperatureC),
    vegetationDensity: clamp(input.vegetationDensity, 'vegetationDensity', DEFAULT_ENV_PARAMS.vegetationDensity),
    vegetationMoisturePct: clamp(
      input.vegetationMoisturePct,
      'vegetationMoisturePct',
      DEFAULT_ENV_PARAMS.vegetationMoisturePct
    ),
    terrainElevationOffsetM: clamp(
      input.terrainElevationOffsetM,
      'terrainElevationOffsetM',
      DEFAULT_ENV_PARAMS.terrainElevationOffsetM
    ),
    terrainSlopeFactor: clamp(input.terrainSlopeFactor, 'terrainSlopeFactor', DEFAULT_ENV_PARAMS.terrainSlopeFactor),
  };
}

/**
 * Computes unit direction vector toward which wind is blowing.
 * Meteorological convention: windDirectionDeg is where wind blows FROM (0=N, 90=E, 180=S, 270=W).
 */
export function getWindBlowVector(windDirectionDeg: number): { dx: number; dy: number } {
  const toRad = ((windDirectionDeg + 180) % 360) * (Math.PI / 180);
  return {
    dx: Math.sin(toRad),
    dy: -Math.cos(toRad), // grid y grows southward
  };
}

export interface DerivedAtmosphericFactors {
  windFactor: number;         // min(2.6, windSpeedKmh / 22); saturates at ~57.2 km/h (input max is 80 km/h)
  humidityDamping: number;    // 0.15 (RH ≥ 92.92%) to ~1.1057 (RH = 5%); intercept 1.16
  tempModifier: number;       // clamp [0.72, 1.48], effective range 0.78–1.48 (floors at 0.78 for localTempC ≤ 12 °C)
  moistureDamping: number;    // exponential synthetic fuel-moisture damping (0.06 floor unreachable; min ≈ 0.0887 at 0.95)
  elevationCooling: number;   // neutral (1.0) compatibility field; lapse cooling is applied solely via localTempC/tempModifier
}

/**
 * Translates raw meteorological & fuel parameters into dimensionless modifiers
 * consumed by the probabilistic cellular automata spread kernel.
 */
export function deriveAtmosphericFactors(
  params: EnvironmentalParams,
  cellElevationM: number,
  cellLocalMoisture: number
): DerivedAtmosphericFactors {
  // Saturates at 2.6 once windSpeedKmh reaches ~57.2 km/h (configurable range extends to 80 km/h)
  const windFactor = Math.min(2.6, params.windSpeedKmh / 22);
  const humidityDamping = Math.max(0.15, 1.16 - params.humidityPct / 92);

  // Subtle adiabatic lapse rate adjustment (~ -0.0065 °C/m relative to 400m reference)
  const effectiveElev = Math.max(0, cellElevationM + params.terrainElevationOffsetM);
  const localTempC = params.temperatureC - ((effectiveElev - 400) * 0.0065);
  const tempModifier = Math.max(0.72, Math.min(1.48, 0.78 + Math.max(0, localTempC - 12) / 52));

  // Combine user-configured baseline vegetation moisture (%) with synthetic procedural cell-local moisture
  const baseMoistureFrac = params.vegetationMoisturePct / 100;
  const combinedMoisture = Math.max(
    0.04,
    Math.min(0.95, baseMoistureFrac * 0.72 + cellLocalMoisture * 0.28)
  );
  // Exponential moisture extinction inspired by Rothermel moisture-of-extinction damping
  const moistureDamping = Math.max(0.06, Math.exp(-combinedMoisture * 2.55));
  // Elevation cooling is already captured by the adiabatic lapse rate in localTempC -> tempModifier;
  // keep elevationCooling neutral (1.0) to avoid double-counting the same physical effect.
  const elevationCooling = 1;

  return {
    windFactor,
    humidityDamping,
    tempModifier,
    moistureDamping,
    elevationCooling,
  };
}
