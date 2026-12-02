import { useEffect, useState } from 'react';
import { segmentImage } from './api/segmentApi';
import './App.css';

const ALLOWED_TYPES = ['image/jpeg', 'image/png'];
const MAX_SIZE_MB = 10;

function CountUp({ value, duration = 900 }) {
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    const reduceMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)'
    ).matches;
    let frame;
    const start = performance.now();

    const tick = (now) => {
      const progress = reduceMotion
        ? 1
        : Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(value * eased);
      if (progress < 1) frame = requestAnimationFrame(tick);
    };

    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value, duration]);

  return <>{display.toFixed(2)}</>;
}

function StatCard({ label, value, tone }) {
  return (
    <div className={`stat-card ${tone}`}>
      <span className="stat-label">{label}</span>
      <span className="stat-value">
        <CountUp value={value} />%
      </span>
      <div className="meter">
        <div
          className="meter-fill"
          style={{ '--value': `${Math.min(value, 100)}%` }}
        />
      </div>
    </div>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const reset = () => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError('');
  };

  const acceptFile = (selected) => {
    setResult(null);
    setError('');
    if (!selected) return;
    if (!ALLOWED_TYPES.includes(selected.type)) {
      setError('Only JPEG and PNG images are supported.');
      return;
    }
    if (selected.size > MAX_SIZE_MB * 1024 * 1024) {
      setError(`Image is larger than ${MAX_SIZE_MB} MB.`);
      return;
    }
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    acceptFile(event.dataTransfer.files[0]);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError('');
    setResult(null);
    try {
      setResult(await segmentImage(file));
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          'Could not reach the server. Is the backend running?'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div className="glow glow-one" aria-hidden="true" />
      <div className="glow glow-two" aria-hidden="true" />

      <main className="container">
        <header className="hero">
          <span className="badge">Digital Image Processing</span>
          <h1>
            Road <span className="gradient-text">Damage</span> Segmentation
          </h1>
          <p>
            Upload a road photo and detect cracks and potholes using classical
            image processing.
          </p>
        </header>

        <section className="card">
          {!file ? (
            <label
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
            >
              <input
                type="file"
                accept="image/jpeg,image/png"
                onChange={(e) => acceptFile(e.target.files[0])}
              />
              <span className="drop-icon" aria-hidden="true">
                ⬆
              </span>
              <strong>Drag and drop a road image here</strong>
              <span className="muted">
                or click to browse (JPEG or PNG, up to {MAX_SIZE_MB} MB)
              </span>
            </label>
          ) : (
            <div className="file-bar">
              <span className="file-name" title={file.name}>
                {file.name}
              </span>
              <div className="actions">
                <button
                  className="btn btn-ghost"
                  onClick={reset}
                  disabled={loading}
                >
                  Remove
                </button>
                <button
                  className="btn btn-primary"
                  onClick={handleAnalyze}
                  disabled={loading}
                >
                  {loading && <span className="spinner" aria-hidden="true" />}
                  {loading ? 'Analyzing...' : 'Analyze'}
                </button>
              </div>
            </div>
          )}

          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}

          {previewUrl && (
            <div className="images">
              <figure className={`frame ${loading ? 'scanning' : ''}`}>
                <img src={previewUrl} alt="Original road" />
                <figcaption>Original</figcaption>
              </figure>

              {result && (
                <figure className="frame reveal">
                  <img
                    src={`data:image/png;base64,${result.overlay_png_base64}`}
                    alt="Segmentation result"
                  />
                  <figcaption>Result</figcaption>
                </figure>
              )}
            </div>
          )}

          {result && (
            <div className="results reveal">
              <div className="stats">
                <StatCard
                  label="Cracks"
                  value={result.crack_percent}
                  tone="crack"
                />
                <StatCard
                  label="Potholes"
                  value={result.pothole_percent}
                  tone="pothole"
                />
              </div>
              <div className="legend">
                <span className="chip crack">Red: cracks</span>
                <span className="chip pothole">Yellow: potholes</span>
              </div>
            </div>
          )}
        </section>

        <footer className="footer">
          Percentages show the share of the image area flagged as damage.
        </footer>
      </main>
    </div>
  );
}

export default App;