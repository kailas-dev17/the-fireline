import type {
  CellState,
  IncidentSeverity,
  IncidentStatus,
  UnitStatus,
  UnitType,
  VegetationType,
} from '../types/fireline';

export function degToCompass(deg: number): string {
  const dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  const norm = ((deg % 360) + 360) % 360;
  return dirs[Math.round(norm / 22.5) % 16];
}

export function formatSimDuration(elapsedMinutes: number): string {
  const h = Math.floor(elapsedMinutes / 60);
  const m = elapsedMinutes % 60;
  return `${h}h ${m.toString().padStart(2, '0')}m`;
}

export function formatCoordKm(cell: number): string {
  return `${(cell * 0.1).toFixed(1)} km`;
}

export function cellStateLabel(state: CellState | number): string {
  switch (state) {
    case 0:
      return 'Unburned Fuel';
    case 1:
      return 'Active Burning';
    case 2:
      return 'Burned Scar';
    case 3:
      return 'Constructed Firebreak';
    case 4:
      return 'Water Barrier';
    default:
      return 'Unknown';
  }
}

export function vegetationLabel(v: VegetationType): string {
  switch (v) {
    case 'pine_forest':
      return 'Pine Forest';
    case 'chaparral':
      return 'Chaparral Scrub';
    case 'grassland':
      return 'Grassland';
    case 'alpine_meadow':
      return 'Alpine Meadow';
    case 'urban_edge':
      return 'WUI Edge';
    case 'bare_rock':
      return 'Bare Rock';
    case 'water':
      return 'Water Body';
  }
}

export function unitTypeLabel(t: UnitType): string {
  switch (t) {
    case 'engine':
      return 'Engine Crew';
    case 'hotshot_crew':
      return 'Hotshot Crew';
    case 'helicopter':
      return 'Helitack';
    case 'air_tanker':
      return 'Air Tanker';
    case 'recon_drone':
      return 'Recon Drone';
  }
}

export function unitTypeGlyph(t: UnitType): string {
  switch (t) {
    case 'engine':
      return 'E';
    case 'hotshot_crew':
      return 'H';
    case 'helicopter':
      return 'R';
    case 'air_tanker':
      return 'A';
    case 'recon_drone':
      return 'D';
  }
}

export function unitStatusColor(s: UnitStatus): string {
  switch (s) {
    case 'suppressing':
      return 'text-[#f87171]';
    case 'en_route':
      return 'text-[#f2b154]';
    case 'refilling':
      return 'text-[#38bdf8]';
    case 'cooldown':
      return 'text-[#9aa8b8]';
    case 'idle':
      return 'text-[#3ec481]';
    case 'offline':
      return 'text-[#768598]';
  }
}

export function incidentSeverityColor(sev: IncidentSeverity): string {
  switch (sev) {
    case 'critical':
      return 'text-[#f87171]';
    case 'high':
      return 'text-[#fb923c]';
    case 'moderate':
      return 'text-[#f2b154]';
    case 'low':
      return 'text-[#3ec481]';
  }
}

export function incidentStatusText(s: IncidentStatus): string {
  switch (s) {
    case 'active':
      return '▲ Active';
    case 'monitoring':
      return '○ Monitoring';
    case 'contained':
      return '● Contained';
    case 'resolved':
      return '✓ Resolved';
  }
}
