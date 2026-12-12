import React, { useEffect, useId, useMemo, useRef } from 'react';

const SEVERITY_COLOUR = { minor: '#34d399', moderate: '#fbbf24', severe: '#f87171', none: '#94a3b8' };

/** Colour ramp used for the Grad-CAM-style attention heatmap. */
function heatColour(v) {
  const stops = [
    [0.0, [0, 0, 0, 0]],
    [0.22, [56, 189, 248, 90]],
    [0.45, [45, 212, 191, 150]],
    [0.66, [251, 191, 36, 190]],
    [0.85, [249, 115, 22, 215]],
    [1.0, [239, 68, 68, 240]],
  ];
  const x = Math.min(1, Math.max(0, v));
  for (let i = 1; i < stops.length; i++) {
    const [p1, c1] = stops[i - 1];
    const [p2, c2] = stops[i];
    if (x <= p2) {
      const t = (x - p1) / (p2 - p1 || 1);
      return c1.map((c, idx) => Math.round(c + (c2[idx] - c) * t));
    }
  }
  return stops[stops.length - 1][1];
}

/**
 * Claim photo with model evidence drawn on top:
 *  - `highlight`: dims everything except the accepted damage regions, so the damaged part
 *    is the only bright area of the photo (an SVG mask cuts holes in a dark scrim)
 *  - segmentation/attention heatmap (canvas, bilinear-scaled by the browser)
 *  - detected damage bounding boxes with part + severity labels
 * Coordinates are normalised (0..1) by the API so any render size stays aligned.
 */
export default function PhotoOverlay({
  src,
  regions = [],
  heatmap,
  showHeat = true,
  showBoxes = true,
  highlight = false,
  activeId,
  onSelect,
}) {
  const heatRef = useRef(null);
  const maskId = `spotlight-${useId().replace(/[^a-zA-Z0-9-]/g, '')}`;

  const heatUrl = useMemo(() => {
    if (!heatmap || !heatmap.values?.length) return null;
    const { cols, rows, values } = heatmap;
    const canvas = document.createElement('canvas');
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(cols, rows);
    for (let i = 0; i < values.length; i++) {
      const [r, g, b, a] = heatColour(values[i]);
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = a;
    }
    ctx.putImageData(img, 0, 0);
    return canvas.toDataURL('image/png');
  }, [heatmap]);

  useEffect(() => {
    if (heatRef.current && heatUrl) heatRef.current.src = heatUrl;
  }, [heatUrl]);

  if (!src) return null;

  // A little breathing room around each damaged area so the panel edge stays visible.
  const pad = 1.2;
  const spotlightOn = highlight && regions.length > 0;

  return (
    <div className="photo-stage">
      <img src={src} alt="Claim photo with damage assessment overlay" />

      {spotlightOn && (
        <svg
          className="spotlight"
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          aria-hidden="true"
          data-testid="damage-spotlight"
        >
          <defs>
            <mask id={maskId}>
              <rect x="0" y="0" width="100" height="100" fill="#fff" />
              {regions.map((r) => (
                <rect
                  key={r.id}
                  x={Math.max(0, r.bbox.x * 100 - pad)}
                  y={Math.max(0, r.bbox.y * 100 - pad)}
                  width={Math.min(100, r.bbox.w * 100 + pad * 2)}
                  height={Math.min(100, r.bbox.h * 100 + pad * 2)}
                  rx="1.2"
                  fill="#000"
                />
              ))}
            </mask>
          </defs>
          <rect x="0" y="0" width="100" height="100" fill="rgba(4,12,22,0.66)" mask={`url(#${maskId})`} />
        </svg>
      )}

      {showHeat && heatUrl && (
        <img ref={heatRef} className="heat" alt="" aria-hidden="true" />
      )}

      {showBoxes && (
        <div className="boxes">
          {regions.map((region) => {
            const active = activeId === region.id;
            const colour = SEVERITY_COLOUR[region.severity] || SEVERITY_COLOUR.none;
            return (
              <button
                key={region.id}
                type="button"
                onClick={() => onSelect?.(region.id)}
                title={`${region.partLabel} — ${region.severity} (confidence ${(region.confidence * 100).toFixed(0)}%)`}
                style={{
                  position: 'absolute',
                  left: `${region.bbox.x * 100}%`,
                  top: `${region.bbox.y * 100}%`,
                  width: `${region.bbox.w * 100}%`,
                  height: `${region.bbox.h * 100}%`,
                  border: `${active ? 2.5 : 1.6}px solid ${colour}`,
                  borderRadius: 6,
                  boxShadow: active ? `0 0 0 3px ${colour}33, 0 0 22px ${colour}66` : 'none',
                  background: active ? `${colour}18` : 'transparent',
                  padding: 0,
                  cursor: 'pointer',
                  pointerEvents: 'auto',
                }}
              >
                {spotlightOn && (
                  <span
                    className="focus-ring"
                    aria-hidden="true"
                    style={{ borderColor: colour, borderRadius: 8 }}
                  />
                )}
                <span
                  style={{
                    position: 'absolute',
                    left: -1,
                    top: -18,
                    fontSize: 10,
                    fontWeight: 700,
                    lineHeight: '15px',
                    padding: '0 5px',
                    borderRadius: 4,
                    color: '#04121a',
                    background: colour,
                    whiteSpace: 'nowrap',
                  }}
                >
                  {region.partLabel} · {region.severity}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export { SEVERITY_COLOUR };
