# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1 — Frontend Production Build (Vite + React 19)
# ==============================================================================
FROM node:24-slim AS builder

WORKDIR /app

# Install full dependencies reproducibly from package-lock.json
COPY package.json package-lock.json ./
RUN npm ci

# Copy build configuration and frontend sources required by Vite
COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src

# Build production SPA into /app/dist
RUN npm run build


# ==============================================================================
# Stage 2 — Production Runtime (Express + Native Node 24 TypeScript & Workers)
# ==============================================================================
FROM node:24-slim AS runtime

WORKDIR /app

# Production Cloud Run environment defaults (secrets are NEVER baked into image)
ENV NODE_ENV=production \
    PORT=8080 \
    READ_ONLY_PUBLIC_MODE=true

# Install production runtime dependencies only (omits typescript, tsx, esbuild, @types/*, etc.)
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force

# Copy built frontend SPA from builder stage
COPY --from=builder /app/dist ./dist

# Copy Express server and worker runtime TypeScript modules (executed natively by Node 24 LTS)
COPY server.ts ./server.ts
COPY server ./server

# Copy strictly the verified src/ directories imported at runtime by server.ts and workers
# (Excludes frontend-only src/components, src/decisionIntel, src/visualization, App.tsx, main.tsx)
COPY src/agents ./src/agents
COPY src/blackout ./src/blackout
COPY src/engine ./src/engine
COPY src/envData ./src/envData
COPY src/lib ./src/lib
COPY src/optimization ./src/optimization
COPY src/predictive ./src/predictive
COPY src/stressTesting ./src/stressTesting
COPY src/types ./src/types

# Copy canonical read-only BLACKOUT datasets (6 CSVs) and persisted seed .data stores
# Note: Cloud Run's local container filesystem is ephemeral across instance replacement;
# .data/ serves as the packaged immutable seed state (active CAL01-RF-P3-202612 + legacy CAL01-RF-202612).
COPY datasets/blackout ./datasets/blackout
COPY .data ./.data

# Ensure non-root ownership and drop root privileges
RUN chown -R node:node /app
USER node

# Expose Cloud Run default PORT (server.ts binds 0.0.0.0 and reads process.env.PORT)
EXPOSE 8080

CMD ["node", "server.ts"]
