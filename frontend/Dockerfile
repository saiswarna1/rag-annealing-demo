# Frontend image: the split-screen page, served by nginx, which also passes /api to the backend.
# Built by docker-compose.yml (build context = this folder).

# 1) Build the page (React + Vite) into plain files in /app/dist.
FROM node:24-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm test && npm run build

# 2) Serve those files. Nothing from Node is left in this image.
FROM nginx:stable-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
