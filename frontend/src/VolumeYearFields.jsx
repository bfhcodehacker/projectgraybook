const volumes = [1, 2, 3, 4, 5, 6, 7, 8]
const years = [1941, 1942, 1943, 1944, 1945]

export default function VolumeYearFields({ filters, setFilters }) {
  return (
    <>
      <label>
        Volume
        <select value={filters.volume} onChange={(event) => setFilters({ ...filters, volume: event.target.value })}>
          <option value="">All volumes</option>
          {volumes.map((volume) => <option key={volume} value={volume}>Volume {volume}</option>)}
        </select>
      </label>
      <label>
        Year
        <select value={filters.year} onChange={(event) => setFilters({ ...filters, year: event.target.value })}>
          <option value="">All years</option>
          {years.map((year) => <option key={year} value={year}>{year}</option>)}
        </select>
      </label>
    </>
  )
}
