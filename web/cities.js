// Offline city directory (about 110 cities) plus the Open-Meteo geocoder for anything else.
// Geocoder results are ranked by population, so "Tampa" finds Tampa, Florida first.

export const CITIES = [
  // India
  { name: "New Delhi", country: "India", lat: 28.6139, lon: 77.2090 },
  { name: "Delhi", country: "India", lat: 28.6139, lon: 77.2090 },
  { name: "Mumbai", country: "India", lat: 19.0760, lon: 72.8777 },
  { name: "Bengaluru", country: "India", lat: 12.9716, lon: 77.5946 },
  { name: "Bangalore", country: "India", lat: 12.9716, lon: 77.5946 },
  { name: "Kolkata", country: "India", lat: 22.5726, lon: 88.3639 },
  { name: "Chennai", country: "India", lat: 13.0827, lon: 80.2707 },
  { name: "Hyderabad", country: "India", lat: 17.3850, lon: 78.4867 },
  { name: "Pune", country: "India", lat: 18.5204, lon: 73.8567 },
  { name: "Ahmedabad", country: "India", lat: 23.0225, lon: 72.5714 },
  { name: "Jaipur", country: "India", lat: 26.9124, lon: 75.7873 },
  { name: "Lucknow", country: "India", lat: 26.8467, lon: 80.9462 },
  { name: "Chandigarh", country: "India", lat: 30.7333, lon: 76.7794 },
  { name: "Kochi", country: "India", lat: 9.9312, lon: 76.2673 },
  { name: "Thiruvananthapuram", country: "India", lat: 8.5241, lon: 76.9366 },
  { name: "Bhopal", country: "India", lat: 23.2599, lon: 77.4126 },
  { name: "Indore", country: "India", lat: 22.7196, lon: 75.8577 },
  { name: "Nagpur", country: "India", lat: 21.1458, lon: 79.0882 },
  { name: "Patna", country: "India", lat: 25.5941, lon: 85.1376 },
  { name: "Guwahati", country: "India", lat: 26.1445, lon: 91.7362 },
  { name: "Bhubaneswar", country: "India", lat: 20.2961, lon: 85.8245 },
  { name: "Visakhapatnam", country: "India", lat: 17.6868, lon: 83.2185 },
  { name: "Surat", country: "India", lat: 21.1702, lon: 72.8311 },
  { name: "Varanasi", country: "India", lat: 25.3176, lon: 82.9739 },
  { name: "Amritsar", country: "India", lat: 31.6340, lon: 74.8723 },
  { name: "Srinagar", country: "India", lat: 34.0837, lon: 74.7973 },
  { name: "Leh", country: "India", lat: 34.1526, lon: 77.5771 },
  { name: "Shimla", country: "India", lat: 31.1048, lon: 77.1734 },
  { name: "Goa (Panaji)", country: "India", lat: 15.4909, lon: 73.8278 },
  { name: "Ranchi", country: "India", lat: 23.3441, lon: 85.3096 },
  { name: "Coimbatore", country: "India", lat: 11.0168, lon: 76.9558 },
  { name: "Dehradun", country: "India", lat: 30.3165, lon: 78.0322 },
  // South & Southeast Asia
  { name: "Kathmandu", country: "Nepal", lat: 27.7172, lon: 85.3240 },
  { name: "Dhaka", country: "Bangladesh", lat: 23.8103, lon: 90.4125 },
  { name: "Colombo", country: "Sri Lanka", lat: 6.9271, lon: 79.8612 },
  { name: "Karachi", country: "Pakistan", lat: 24.8607, lon: 67.0011 },
  { name: "Lahore", country: "Pakistan", lat: 31.5204, lon: 74.3587 },
  { name: "Singapore", country: "Singapore", lat: 1.3521, lon: 103.8198 },
  { name: "Bangkok", country: "Thailand", lat: 13.7563, lon: 100.5018 },
  { name: "Jakarta", country: "Indonesia", lat: -6.2088, lon: 106.8456 },
  { name: "Kuala Lumpur", country: "Malaysia", lat: 3.1390, lon: 101.6869 },
  { name: "Manila", country: "Philippines", lat: 14.5995, lon: 120.9842 },
  { name: "Hanoi", country: "Vietnam", lat: 21.0278, lon: 105.8342 },
  { name: "Ho Chi Minh City", country: "Vietnam", lat: 10.8231, lon: 106.6297 },
  // East Asia & Oceania
  { name: "Tokyo", country: "Japan", lat: 35.6762, lon: 139.6503 },
  { name: "Osaka", country: "Japan", lat: 34.6937, lon: 135.5023 },
  { name: "Seoul", country: "South Korea", lat: 37.5665, lon: 126.9780 },
  { name: "Beijing", country: "China", lat: 39.9042, lon: 116.4074 },
  { name: "Shanghai", country: "China", lat: 31.2304, lon: 121.4737 },
  { name: "Hong Kong", country: "China", lat: 22.3193, lon: 114.1694 },
  { name: "Taipei", country: "Taiwan", lat: 25.0330, lon: 121.5654 },
  { name: "Sydney", country: "Australia", lat: -33.8688, lon: 151.2093 },
  { name: "Melbourne", country: "Australia", lat: -37.8136, lon: 144.9631 },
  { name: "Auckland", country: "New Zealand", lat: -36.8485, lon: 174.7633 },
  // Middle East & Africa
  { name: "Dubai", country: "UAE", lat: 25.2048, lon: 55.2708 },
  { name: "Abu Dhabi", country: "UAE", lat: 24.4539, lon: 54.3773 },
  { name: "Riyadh", country: "Saudi Arabia", lat: 24.7136, lon: 46.6753 },
  { name: "Doha", country: "Qatar", lat: 25.2854, lon: 51.5310 },
  { name: "Istanbul", country: "Turkey", lat: 41.0082, lon: 28.9784 },
  { name: "Cairo", country: "Egypt", lat: 30.0444, lon: 31.2357 },
  { name: "Nairobi", country: "Kenya", lat: -1.2921, lon: 36.8219 },
  { name: "Lagos", country: "Nigeria", lat: 6.5244, lon: 3.3792 },
  { name: "Johannesburg", country: "South Africa", lat: -26.2041, lon: 28.0473 },
  { name: "Cape Town", country: "South Africa", lat: -33.9249, lon: 18.4241 },
  // Europe
  { name: "London", country: "UK", lat: 51.5072, lon: -0.1276 },
  { name: "Paris", country: "France", lat: 48.8566, lon: 2.3522 },
  { name: "Berlin", country: "Germany", lat: 52.5200, lon: 13.4050 },
  { name: "Munich", country: "Germany", lat: 48.1351, lon: 11.5820 },
  { name: "Zurich", country: "Switzerland", lat: 47.3769, lon: 8.5417 },
  { name: "Amsterdam", country: "Netherlands", lat: 52.3676, lon: 4.9041 },
  { name: "Madrid", country: "Spain", lat: 40.4168, lon: -3.7038 },
  { name: "Barcelona", country: "Spain", lat: 41.3874, lon: 2.1686 },
  { name: "Rome", country: "Italy", lat: 41.9028, lon: 12.4964 },
  { name: "Milan", country: "Italy", lat: 45.4642, lon: 9.1900 },
  { name: "Vienna", country: "Austria", lat: 48.2082, lon: 16.3738 },
  { name: "Stockholm", country: "Sweden", lat: 59.3293, lon: 18.0686 },
  { name: "Oslo", country: "Norway", lat: 59.9139, lon: 10.7522 },
  { name: "Warsaw", country: "Poland", lat: 52.2297, lon: 21.0122 },
  { name: "Athens", country: "Greece", lat: 37.9838, lon: 23.7275 },
  { name: "Lisbon", country: "Portugal", lat: 38.7223, lon: -9.1393 },
  { name: "Dublin", country: "Ireland", lat: 53.3498, lon: -6.2603 },
  { name: "Moscow", country: "Russia", lat: 55.7558, lon: 37.6173 },
  { name: "Reykjavik", country: "Iceland", lat: 64.1466, lon: -21.9426 },
  // Americas
  { name: "New York", country: "USA", lat: 40.7128, lon: -74.0060 },
  { name: "San Francisco", country: "USA", lat: 37.7749, lon: -122.4194 },
  { name: "Los Angeles", country: "USA", lat: 34.0522, lon: -118.2437 },
  { name: "Chicago", country: "USA", lat: 41.8781, lon: -87.6298 },
  { name: "Seattle", country: "USA", lat: 47.6062, lon: -122.3321 },
  { name: "Miami", country: "USA", lat: 25.7617, lon: -80.1918 },
  { name: "Austin", country: "USA", lat: 30.2672, lon: -97.7431 },
  { name: "Boston", country: "USA", lat: 42.3601, lon: -71.0589 },
  { name: "Washington, D.C.", country: "USA", lat: 38.9072, lon: -77.0369 },
  { name: "Denver", country: "USA", lat: 39.7392, lon: -104.9903 },
  { name: "Honolulu", country: "USA", lat: 21.3069, lon: -157.8583 },
  { name: "Toronto", country: "Canada", lat: 43.6532, lon: -79.3832 },
  { name: "Vancouver", country: "Canada", lat: 49.2827, lon: -123.1207 },
  { name: "Montreal", country: "Canada", lat: 45.5017, lon: -73.5673 },
  { name: "Mexico City", country: "Mexico", lat: 19.4326, lon: -99.1332 },
  { name: "São Paulo", country: "Brazil", lat: -23.5505, lon: -46.6333 },
  { name: "Rio de Janeiro", country: "Brazil", lat: -22.9068, lon: -43.1729 },
  { name: "Buenos Aires", country: "Argentina", lat: -34.6037, lon: -58.3816 },
  { name: "Santiago", country: "Chile", lat: -33.4489, lon: -70.6693 },
  { name: "Lima", country: "Peru", lat: -12.0464, lon: -77.0428 },
  { name: "Bogotá", country: "Colombia", lat: 4.7110, lon: -74.0721 },
];

export function matchLocalCities(query, limit = 6) {
  const q = query.trim().toLowerCase();
  if (!q) return [];
  const starts = [];
  const contains = [];
  const seen = new Set();
  for (const c of CITIES) {
    const key = `${c.lat.toFixed(2)},${c.lon.toFixed(2)}`;
    const full = `${c.name}, ${c.country}`.toLowerCase();
    if (c.name.toLowerCase().startsWith(q)) {
      if (!seen.has(key)) { starts.push(c); seen.add(key); }
    } else if (full.includes(q)) {
      if (!seen.has(key)) { contains.push(c); seen.add(key); }
    }
  }
  return [...starts, ...contains].slice(0, limit);
}

/**
 * Resolve any location string:
 * 1) "lat, lon" coordinates
 * 2) Exact or prefix match in local city directory
 * 3) Live Open-Meteo Geocoding API (free, no key, CORS-enabled) for any town/city worldwide
 */
export async function resolveLocation(query) {
  const q = query.trim();
  if (!q) return null;

  // 1. Direct coordinates "28.6, 77.2"
  const coordMatch = q.match(/^(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)$/);
  if (coordMatch) {
    const lat = Math.max(-90, Math.min(90, parseFloat(coordMatch[1])));
    const lon = Math.max(-180, Math.min(180, parseFloat(coordMatch[2])));
    return { name: `${Math.abs(lat).toFixed(2)}°${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? "E" : "W"}`, country: "Custom", lat, lon };
  }

  // 2. Exact match in built-in directory
  const ql = q.toLowerCase();
  const exact = CITIES.find((c) => c.name.toLowerCase() === ql || `${c.name}, ${c.country}`.toLowerCase() === ql);
  if (exact) return exact;

  // 3. Online Open-Meteo Geocoding API for any town/city on Earth
  try {
    const resp = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(q)}&count=5&language=en&format=json`);
    if (resp.ok) {
      const data = await resp.json();
      if (data.results && data.results.length > 0) {
        const r = [...data.results].sort((x, y) => (y.population || 0) - (x.population || 0))[0];
        return {
          name: r.name,
          country: [r.admin1, r.country].filter(Boolean).join(", "),
          lat: r.latitude,
          lon: r.longitude,
        };
      }
    }
  } catch {}

  // 4. Fallback to best local prefix/substring match
  const local = matchLocalCities(q, 1);
  return local.length > 0 ? local[0] : null;
}

export async function searchLocations(query) {
  const local = matchLocalCities(query, 5);
  if (query.trim().length < 2) return local;
  try {
    const resp = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(query.trim())}&count=5&language=en&format=json`);
    if (resp.ok) {
      const data = await resp.json();
      if (data.results) {
        data.results.sort((x, y) => (y.population || 0) - (x.population || 0));
        const merged = [...local];
        const seen = new Set(local.map((c) => `${c.name.toLowerCase()}|${Math.round(c.lat)}`));
        for (const r of data.results) {
          const k = `${r.name.toLowerCase()}|${Math.round(r.latitude)}`;
          if (!seen.has(k)) {
            merged.push({
              name: r.name,
              country: [r.admin1, r.country].filter(Boolean).join(", "),
              lat: r.latitude,
              lon: r.longitude,
            });
            seen.add(k);
          }
        }
        return merged.slice(0, 6);
      }
    }
  } catch {}
  return local;
}
