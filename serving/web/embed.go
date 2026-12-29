// Package web holds the status page the server serves at GET /: try a query,
// run a load test, watch the replicas, and read the offline measurements.
// The files are embedded in the binary, so the page always matches the
// server that serves it.
package web

import "embed"

//go:embed index.html app.js style.css
var FS embed.FS
