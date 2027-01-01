// India state metadata & ICAR Agro-Climatic Zone mapping
// Note: Map geometry is loaded directly from /india_states.geojson (721 KB, 36 states/UTs)

export interface ZoneMeta {
  zone_id: number;
  name: string;
  shortName: string;
  color: string;
}

export const ICAR_ZONES: Record<number, ZoneMeta> = {
  1: { zone_id: 1, name: "Western Himalayas", shortName: "W. Himalayas", color: "#38bdf8" },
  2: { zone_id: 2, name: "Eastern Himalayas", shortName: "E. Himalayas", color: "#2dd4bf" },
  3: { zone_id: 3, name: "Lower Gangetic Plain", shortName: "Lower Gangetic", color: "#f59e0b" },
  4: { zone_id: 4, name: "Middle Gangetic Plain", shortName: "Mid Gangetic", color: "#fbbf24" },
  5: { zone_id: 5, name: "Upper Gangetic Plain", shortName: "Upper Gangetic", color: "#4ade80" },
  6: { zone_id: 6, name: "Trans-Gangetic Plain", shortName: "Trans-Gangetic", color: "#22c55e" },
  7: { zone_id: 7, name: "Eastern Plateau & Hills", shortName: "E. Plateau", color: "#a78bfa" },
  8: { zone_id: 8, name: "Central Plateau & Hills", shortName: "Central Plateau", color: "#34d399" },
  9: { zone_id: 9, name: "Western Plateau & Hills", shortName: "W. Plateau", color: "#fb923c" },
  10: { zone_id: 10, name: "Southern Plateau & Hills", shortName: "S. Plateau", color: "#60a5fa" },
  11: { zone_id: 11, name: "East Coast Plains", shortName: "East Coast", color: "#10b981" },
  12: { zone_id: 12, name: "West Coast & Ghats", shortName: "West Coast", color: "#06b6d4" },
  13: { zone_id: 13, name: "Gujarat Plains", shortName: "Gujarat Plains", color: "#eab308" },
  14: { zone_id: 14, name: "Western Dry Region", shortName: "Western Dry", color: "#f97316" },
  15: { zone_id: 15, name: "Islands", shortName: "Islands", color: "#818cf8" },
};

export const STATE_TO_ZONE_ID: Record<string, number> = {
  "Jammu and Kashmir": 1,
  Ladakh: 1,
  "Himachal Pradesh": 1,
  Uttarakhand: 1,
  Assam: 2,
  Meghalaya: 2,
  "Arunachal Pradesh": 2,
  Nagaland: 2,
  Manipur: 2,
  Mizoram: 2,
  Tripura: 2,
  Sikkim: 2,
  "West Bengal": 3,
  Bihar: 3,
  Jharkhand: 4,
  "Uttar Pradesh": 4,
  Delhi: 5,
  Haryana: 5,
  Punjab: 6,
  Chandigarh: 6,
  Chhattisgarh: 7,
  Odisha: 7,
  "Madhya Pradesh": 8,
  Maharashtra: 9,
  Telangana: 9,
  Karnataka: 10,
  "Tamil Nadu": 10,
  Puducherry: 10,
  "Andhra Pradesh": 11,
  Kerala: 12,
  Goa: 12,
  Gujarat: 13,
  "Dadra and Nagar Haveli and Daman and Diu": 13,
  Rajasthan: 14,
  "Andaman and Nicobar": 15,
  Lakshadweep: 15,
};

export function getZoneForState(stateName: string): ZoneMeta {
  const id = STATE_TO_ZONE_ID[stateName] ?? 8;
  return ICAR_ZONES[id];
}
