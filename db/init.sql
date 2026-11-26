CREATE TABLE IF NOT EXISTS vehicle_events (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT 'legacy',
    vehicle_id INTEGER NOT NULL,
    color TEXT NOT NULL,
    plate TEXT,
    speed DOUBLE PRECISION,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    direction TEXT NOT NULL CHECK (direction IN ('in', 'out')),
    source_id TEXT NOT NULL DEFAULT 'traffic'
);

ALTER TABLE vehicle_events ADD COLUMN IF NOT EXISTS session_id TEXT NOT NULL DEFAULT 'legacy';
ALTER TABLE vehicle_events ADD COLUMN IF NOT EXISTS plate TEXT;
ALTER TABLE vehicle_events ADD COLUMN IF NOT EXISTS speed DOUBLE PRECISION;
ALTER TABLE vehicle_events DROP CONSTRAINT IF EXISTS vehicle_events_source_id_vehicle_id_direction_key;
DROP INDEX IF EXISTS vehicle_events_unique;

CREATE UNIQUE INDEX IF NOT EXISTS vehicle_events_unique
    ON vehicle_events (source_id, session_id, vehicle_id, direction);

CREATE INDEX IF NOT EXISTS vehicle_events_timestamp_idx
    ON vehicle_events (timestamp DESC);

CREATE INDEX IF NOT EXISTS vehicle_events_source_timestamp_idx
    ON vehicle_events (source_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS vehicle_sightings (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    vehicle_id INTEGER NOT NULL,
    vehicle_type TEXT NOT NULL DEFAULT 'vehicle',
    color TEXT NOT NULL,
    plate TEXT,
    speed DOUBLE PRECISION,
    first_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source_id TEXT NOT NULL DEFAULT 'traffic',
    UNIQUE (source_id, session_id, vehicle_id)
);

ALTER TABLE vehicle_sightings
    ADD COLUMN IF NOT EXISTS vehicle_type TEXT NOT NULL DEFAULT 'vehicle';

CREATE INDEX IF NOT EXISTS vehicle_sightings_source_seen_idx
    ON vehicle_sightings (source_id, last_seen DESC);
