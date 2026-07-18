(() => {
    "use strict";

    const TAU = Math.PI * 2;

    function mountNetwork(canvas) {
        const ctx = canvas.getContext("2d");
        if (!ctx) return;

        const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        const nodes = [];
        const links = [];
        const random = mulberry32(20260609);
        let width = 0;
        let height = 0;
        let dpr = 1;
        let start = performance.now();

        const resize = () => {
            const rect = canvas.getBoundingClientRect();
            dpr = Math.min(window.devicePixelRatio || 1, 2);
            width = Math.max(1, Math.floor(rect.width * dpr));
            height = Math.max(1, Math.floor(rect.height * dpr));
            if (canvas.width !== width || canvas.height !== height) {
                canvas.width = width;
                canvas.height = height;
                seedLoginNetwork(random, nodes, links, width, height);
            }
        };

        const frame = (now) => {
            resize();
            const time = (now - start) * 0.001;
            drawLoginNetwork(ctx, nodes, links, width, height, dpr, reducedMotion ? 0 : time);
            requestAnimationFrame(frame);
        };

        window.addEventListener("resize", resize);
        requestAnimationFrame(frame);
    }

    function seedLoginNetwork(random, nodes, links, width, height) {
        nodes.length = 0;
        links.length = 0;
        const count = Math.max(48, Math.min(76, Math.round(width / 36)));
        for (let i = 0; i < count; i++) {
            const cluster = random();
            const x = (0.18 + Math.pow(random(), 0.74) * 0.78) * width;
            const y = cluster < 0.34
                ? (0.1 + random() * 0.34) * height
                : (0.36 + Math.pow(random(), 1.08) * 0.52) * height;
            const depth = random();
            nodes.push({
                x,
                y,
                ox: x,
                oy: y,
                radius: (1.5 + random() * 3.6) * (0.85 + depth * 0.7),
                phase: random() * TAU,
                speed: 0.28 + random() * 0.64,
                drift: (5 + random() * 18),
                depth,
                accent: random() > 0.92
            });
        }

        for (let i = 0; i < nodes.length; i++) {
            const distances = [];
            for (let j = 0; j < nodes.length; j++) {
                if (i === j) continue;
                const dx = nodes[i].x - nodes[j].x;
                const dy = nodes[i].y - nodes[j].y;
                const dist = Math.hypot(dx, dy);
                if (dist < width * 0.22) distances.push([j, dist]);
            }
            distances.sort((a, b) => a[1] - b[1]);
            distances.slice(0, 2).forEach(([j, dist]) => {
                if (i < j) links.push({ a: i, b: j, dist, phase: random() * TAU });
            });
        }
    }

    function drawLoginNetwork(ctx, nodes, links, width, height, dpr, time) {
        ctx.clearRect(0, 0, width, height);
        ctx.globalCompositeOperation = "lighter";

        const glow = ctx.createRadialGradient(width * 0.08, height * 0.52, 0, width * 0.08, height * 0.52, width * 0.48);
        glow.addColorStop(0, "rgba(29, 232, 222, 0.28)");
        glow.addColorStop(0.42, "rgba(14, 124, 154, 0.14)");
        glow.addColorStop(1, "rgba(0, 0, 0, 0)");
        ctx.fillStyle = glow;
        ctx.fillRect(0, 0, width, height);

        nodes.forEach((node, index) => {
            node.x = node.ox + Math.sin(time * node.speed + node.phase) * node.drift * dpr;
            node.y = node.oy + Math.cos(time * node.speed * 0.7 + node.phase) * node.drift * 0.5 * dpr;
            const blink = 0.5 + 0.5 * Math.sin(time * (1.35 + node.depth * 1.2) + node.phase + index * 0.53);
            node.alpha = 0.22 + blink * (node.accent ? 0.62 : 0.38);
        });

        ctx.lineWidth = 0.9 * dpr;
        links.forEach((link) => {
            const a = nodes[link.a];
            const b = nodes[link.b];
            const distanceFade = 1 - Math.min(link.dist / (width * 0.22), 1);
            const pulse = 0.58 + Math.sin(time * 0.76 + link.phase) * 0.24;
            const alpha = Math.max(0, distanceFade * pulse) * 0.68;
            ctx.strokeStyle = `rgba(91, 232, 232, ${alpha})`;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
        });

        nodes.forEach((node) => {
            const color = node.accent ? "161, 87, 255" : "83, 242, 236";
            const halo = node.radius * (3.4 + node.depth * 2.2) * dpr;
            const rg = ctx.createRadialGradient(node.x, node.y, 0, node.x, node.y, halo);
            rg.addColorStop(0, `rgba(${color}, ${node.alpha * 0.66})`);
            rg.addColorStop(0.42, `rgba(${color}, ${node.alpha * 0.18})`);
            rg.addColorStop(1, `rgba(${color}, 0)`);
            ctx.fillStyle = rg;
            ctx.beginPath();
            ctx.arc(node.x, node.y, halo, 0, TAU);
            ctx.fill();

            ctx.fillStyle = `rgba(${color}, ${Math.min(0.92, node.alpha + 0.2)})`;
            ctx.beginPath();
            ctx.arc(node.x, node.y, node.radius * dpr, 0, TAU);
            ctx.fill();
        });
        ctx.globalCompositeOperation = "source-over";
    }

    function mulberry32(seed) {
        return function nextRandom() {
            seed |= 0;
            seed = seed + 0x6D2B79F5 | 0;
            let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
            t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
            return ((t ^ t >>> 14) >>> 0) / 4294967296;
        };
    }

    function mount(canvas) {
        const gl = canvas.getContext("webgl", {
            antialias: true,
            alpha: true,
            depth: true,
            powerPreference: "high-performance"
        });

        if (!gl) {
            drawFallback(canvas);
            return;
        }

        const state = {
            yaw: -0.5,
            pitch: 0.66,
            distance: 12.75,
            targetDistance: 12.75,
            targetYaw: -0.5,
            targetPitch: 0.68,
            pointerX: 0,
            pointerY: 0,
            zoomPulse: 0,
            dragging: false,
            lastX: 0,
            lastY: 0,
            start: performance.now(),
            reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        };
        const orbitCenter = [0.0, 0.58, 0.0];

        let program;
        let mesh;
        try {
            program = createProgram(gl, vertexShaderSource, fragmentShaderSource);
            mesh = createSceneMesh();
        } catch (error) {
            console.error("Spectrometer WebGL init failed:", error);
            drawFallback(canvas);
            return;
        }
        const buffer = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);

        const loc = {
            position: gl.getAttribLocation(program, "aPosition"),
            normal: gl.getAttribLocation(program, "aNormal"),
            color: gl.getAttribLocation(program, "aColor"),
            model: gl.getUniformLocation(program, "uModel"),
            viewProj: gl.getUniformLocation(program, "uViewProj"),
            normalMatrix: gl.getUniformLocation(program, "uNormalMatrix"),
            lightA: gl.getUniformLocation(program, "uLightA"),
            lightB: gl.getUniformLocation(program, "uLightB"),
            camera: gl.getUniformLocation(program, "uCamera"),
            time: gl.getUniformLocation(program, "uTime"),
            zoomPulse: gl.getUniformLocation(program, "uZoomPulse")
        };

        gl.enable(gl.DEPTH_TEST);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
        gl.clearColor(0, 0, 0, 0);

        const stride = 9 * 4;
        gl.useProgram(program);
        gl.enableVertexAttribArray(loc.position);
        gl.vertexAttribPointer(loc.position, 3, gl.FLOAT, false, stride, 0);
        gl.enableVertexAttribArray(loc.normal);
        gl.vertexAttribPointer(loc.normal, 3, gl.FLOAT, false, stride, 3 * 4);
        gl.enableVertexAttribArray(loc.color);
        gl.vertexAttribPointer(loc.color, 3, gl.FLOAT, false, stride, 6 * 4);

        const model = mat4Identity();
        const normalMatrix = mat4Identity();
        const viewProj = mat4Identity();

        const resize = () => {
            const rect = canvas.getBoundingClientRect();
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            const width = Math.max(1, Math.floor(rect.width * dpr));
            const height = Math.max(1, Math.floor(rect.height * dpr));
            if (canvas.width !== width || canvas.height !== height) {
                canvas.width = width;
                canvas.height = height;
                gl.viewport(0, 0, width, height);
            }
        };

        const setPointer = (event) => {
            const rect = canvas.getBoundingClientRect();
            state.pointerX = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
            state.pointerY = ((event.clientY - rect.top) / rect.height - 0.5) * 2;
        };

        canvas.addEventListener("pointerdown", (event) => {
            event.preventDefault();
            state.dragging = true;
            state.lastX = event.clientX;
            state.lastY = event.clientY;
            canvas.setPointerCapture(event.pointerId);
        });

        canvas.addEventListener("pointermove", (event) => {
            setPointer(event);
            if (!state.dragging) return;
            const dx = event.clientX - state.lastX;
            const dy = event.clientY - state.lastY;
            state.lastX = event.clientX;
            state.lastY = event.clientY;
            state.targetYaw += dx * 0.0052;
            state.targetPitch = clamp(state.targetPitch + dy * 0.0036, 0.34, 0.98);
        });

        canvas.addEventListener("pointerup", (event) => {
            state.dragging = false;
            if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
        });

        canvas.addEventListener("pointerleave", () => {
            state.pointerX = 0;
            state.pointerY = 0;
        });

        canvas.addEventListener("wheel", (event) => {
            event.preventDefault();
            const next = state.targetDistance * Math.exp(event.deltaY * 0.0018);
            state.targetDistance = clamp(next, 6.8, 13.4);
            state.zoomPulse = clamp(state.zoomPulse + Math.abs(event.deltaY) * 0.0022, 0, 1);
        }, { passive: false });

        window.addEventListener("resize", resize);

        function frame(now) {
            resize();
            const time = (now - state.start) * 0.001;
            if (!state.dragging && !state.reducedMotion) {
                state.targetYaw += 0.00135;
            }
            state.targetPitch = clamp(state.targetPitch, 0.34, 0.98);
            state.distance += (state.targetDistance - state.distance) * 0.12;
            state.zoomPulse *= 0.9;
            state.yaw += (state.targetYaw + state.pointerX * 0.08 - state.yaw) * 0.055;
            state.pitch += (state.targetPitch + state.pointerY * 0.035 - state.pitch) * 0.055;

            const aspect = canvas.width / canvas.height;
            const projection = mat4Perspective(38 * Math.PI / 180, aspect, 0.1, 80);
            const eye = [
                orbitCenter[0] + Math.sin(state.yaw) * Math.cos(state.pitch) * state.distance,
                orbitCenter[1] + Math.sin(state.pitch) * state.distance + 0.7,
                orbitCenter[2] + Math.cos(state.yaw) * Math.cos(state.pitch) * state.distance
            ];
            const view = mat4LookAt(eye, orbitCenter, [0, 1, 0]);
            mat4Multiply(viewProj, projection, view);

            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
            gl.useProgram(program);
            gl.uniformMatrix4fv(loc.model, false, model);
            gl.uniformMatrix4fv(loc.viewProj, false, viewProj);
            gl.uniformMatrix4fv(loc.normalMatrix, false, normalMatrix);
            gl.uniform3f(loc.lightA, -0.35, 0.8, 0.48);
            gl.uniform3f(loc.lightB, 0.72, 0.38, -0.45);
            gl.uniform3fv(loc.camera, eye);
            gl.uniform1f(loc.time, time);
            gl.uniform1f(loc.zoomPulse, state.zoomPulse);
            gl.drawArrays(gl.TRIANGLES, 0, mesh.count);

            requestAnimationFrame(frame);
        }

        requestAnimationFrame(frame);
    }

    function createSceneMesh() {
        const b = new MeshBuilder();
        const metal = [0.66, 0.69, 0.68];
        const dark = [0.05, 0.06, 0.065];
        const graphite = [0.24, 0.23, 0.22];
        const teal = [0.08, 0.48, 0.54];
        const amber = [1.0, 0.63, 0.18];
        const glass = [0.5, 0.78, 0.82];

        addBaseAssembly(b, metal, dark, graphite);
        addSampleStage(b, metal, dark, glass);

        addDialDetails(b, metal, dark, graphite, teal, amber);

        addTelescope(b, [-2.48, 1.54, 0.58], -0.11, 2.8, metal, dark);
        addTelescope(b, [2.34, 1.66, -0.52], Math.PI + 0.16, 2.62, metal, dark);
        addSupport(b, [-2.28, 0.62, 0.62], -0.11, 1.28, metal, dark);
        addSupport(b, [2.1, 0.66, -0.46], Math.PI + 0.16, 1.38, metal, dark);

        b.box([2.92, 0.34, -1.76], [0.46, 0.38, 0.46], dark, [0, 0.26, 0]);
        b.cylinderBetween([2.72, 0.56, -1.52], [2.42, 1.18, -0.86], 0.026, 10, dark);
        b.cylinderBetween([2.42, 1.18, -0.86], [2.03, 1.42, -0.58], 0.022, 10, dark);

        for (let x = -3; x <= 3; x++) {
            b.lineBox([x, -0.91, 0], [0.012, 0.02, 6.0], [0.08, 0.35, 0.39]);
            b.lineBox([0, -0.905, x], [6.0, 0.02, 0.012], [0.08, 0.35, 0.39]);
        }
        return b.build();
    }

    function addBaseAssembly(b, metal, dark, graphite) {
        b.cylinder([0, -0.34, 0], 2.18, 0.24, 128, metal);
        b.cylinder([0, -0.16, 0], 2.04, 0.22, 128, [0.78, 0.84, 0.82]);
        b.cylinder([0, 0.04, 0], 1.82, 0.16, 128, dark);
        b.cylinder([0, 0.12, 0], 1.58, 0.06, 128, graphite);
        b.cylinder([0, -0.62, 0], 1.0, 0.22, 96, [0.52, 0.6, 0.58]);

        const footAngles = [Math.PI / 2, Math.PI / 2 + TAU / 3, Math.PI / 2 - TAU / 3];
        footAngles.forEach((a) => {
            const x = Math.cos(a) * 1.42;
            const z = Math.sin(a) * 1.42;
            b.box([x, -0.66, z], [1.74, 0.26, 0.48], metal, [0, -a, 0]);
            b.box([Math.cos(a) * 2.08, -0.83, Math.sin(a) * 2.08], [0.44, 0.12, 0.28], dark, [0, -a, 0]);
            b.cylinder([Math.cos(a) * 2.18, -0.73, Math.sin(a) * 2.18], 0.15, 0.14, 28, dark);
        });
    }

    function addSampleStage(b, metal, dark, glass) {
        const brass = [0.78, 0.53, 0.24];
        const paleMetal = [0.75, 0.86, 0.84];
        const shadowMetal = [0.14, 0.28, 0.3];
        b.cylinder([0, 0.22, 0], 1.08, 0.08, 128, [0.3, 0.38, 0.38]);
        b.cylinder([0, 0.34, 0], 0.64, 0.24, 96, metal);
        b.cylinder([0, 0.53, 0], 0.52, 0.14, 96, dark);
        b.cylinder([0, 0.66, 0], 0.43, 0.12, 96, metal);
        b.cylinder([0, 0.77, 0], 0.36, 0.1, 90, dark);
        b.cylinder([0, 0.87, 0], 0.29, 0.08, 80, metal);
        b.cylinder([0, 0.94, 0], 0.24, 0.05, 72, paleMetal);
        b.cylinder([0, 1.0, 0], 0.19, 0.035, 64, shadowMetal);
        b.box([0, 1.105, 0], [0.44, 0.27, 0.44], glass, [0, 0.45, 0]);
        b.box([0.03, 1.27, 0.03], [0.34, 0.028, 0.34], paleMetal, [0, 0.45, 0]);
        b.box([-0.18, 1.18, 0.19], [0.13, 0.036, 0.5], metal, [0, -0.35, 0]);
        b.box([0.19, 1.18, -0.18], [0.13, 0.036, 0.5], metal, [0, -0.35, 0]);

        for (let i = 0; i < 4; i++) {
            const a = i / 4 * TAU + Math.PI / 4;
            b.cylinderBetween([Math.cos(a) * 0.26, 0.98, Math.sin(a) * 0.26], [Math.cos(a) * 0.54, 1.02, Math.sin(a) * 0.54], 0.018, 12, paleMetal);
        }

        for (let i = 0; i < 3; i++) {
            const a = i / 3 * TAU + 0.45;
            const x = Math.cos(a) * 0.58;
            const z = Math.sin(a) * 0.58;
            b.cylinder([x, 0.62, z], 0.038, 0.11, 20, brass);
            b.cylinder([x, 0.71, z], 0.062, 0.034, 24, dark);
            b.cylinderBetween([x * 0.9, 0.72, z * 0.9], [x * 0.72, 0.88, z * 0.72], 0.012, 10, metal);
        }

        b.cylinder([0, 1.32, 0], 0.115, 0.06, 28, brass);
        b.cylinder([0, 1.49, 0], 0.026, 0.28, 18, brass);
        b.cylinder([0, 1.68, 0], 0.052, 0.045, 20, brass);
        b.cylinderBetween([-0.46, 1.045, 0.02], [0.46, 1.045, 0.02], 0.022, 12, metal);
        b.cylinderBetween([0.02, 1.045, -0.46], [0.02, 1.045, 0.46], 0.022, 12, metal);
    }

    function addDialDetails(b, metal, dark, graphite, teal, amber) {
        const brightMetal = [0.77, 0.82, 0.8];
        const enamel = [0.88, 0.95, 0.94];
        const ink = [0.015, 0.02, 0.022];
        const scaleInk = [0.025, 0.036, 0.038];
        const tealMark = [0.05, 0.54, 0.58];
        const brass = [0.92, 0.58, 0.17];

        b.cylinder([0, 0.244, 0], 2.12, 0.032, 192, brightMetal);
        b.cylinder([0, 0.282, 0], 2.02, 0.03, 192, enamel);
        b.cylinder([0, 0.304, 0], 1.75, 0.032, 160, dark);
        b.cylinder([0, 0.328, 0], 1.18, 0.024, 128, graphite);
        addSector(b, 0, -0.35, 0.28, 1.48, 0.356, [0.38, 0.48, 0.48], 0.66);
        b.cylinder([0, 0.372, 0], 0.72, 0.02, 96, [0.48, 0.58, 0.57]);
        b.cylinder([0, 0.392, 0], 0.52, 0.016, 96, [0.08, 0.18, 0.19]);

        addMainScale360(b, ink, scaleInk, tealMark);
        addVernierScale(b, -0.34, 1.34, 0.426, amber);
        addVernierScale(b, Math.PI + 0.34, 1.34, 0.414, teal);

        for (let deg = 0; deg < 360; deg += 30) {
            const angle = deg / 360 * TAU;
            const text = String(deg);
            const size = deg % 90 === 0 ? 0.135 : 0.1;
            addDialLabel(b, text, angle, deg % 90 === 0 ? 1.66 : 1.69, size, scaleInk);
        }

        addDialLabel(b, "30", -0.52, 1.12, 0.105, brass);
        addDialLabel(b, "0", -0.36, 1.05, 0.12, brass);
        addDialLabel(b, "30", Math.PI + 0.18, 1.12, 0.105, tealMark);
        addDialLabel(b, "0", Math.PI + 0.34, 1.05, 0.12, tealMark);

        b.cylinderBetween([0, 0.45, 0], [1.52, 0.468, -0.16], 0.014, 14, brass);
        b.cylinderBetween([0, 0.458, 0], [-1.38, 0.468, 0.18], 0.011, 12, tealMark);
        b.cylinder([0, 0.47, 0], 0.12, 0.08, 36, brass);

        for (let i = 0; i < 18; i++) {
            const a = i / 18 * TAU + 0.12;
            const radius = i % 3 === 0 ? 1.86 : 1.62;
            b.cylinder([Math.cos(a) * radius, 0.43, Math.sin(a) * radius], i % 3 === 0 ? 0.044 : 0.032, 0.055, 18, ink);
            b.cylinder([Math.cos(a) * radius, 0.474, Math.sin(a) * radius], 0.015, 0.018, 14, brightMetal);
        }

        addKnurledScrew(b, [1.96, 0.42, -0.54], -0.52, dark, brightMetal);
        addKnurledScrew(b, [1.72, 0.48, 0.88], 0.25, dark, brightMetal);
        addKnurledScrew(b, [-1.84, 0.42, 0.42], Math.PI + 0.3, dark, brightMetal);
    }

    function addMainScale360(b, ink, scaleInk, tealMark) {
        for (let i = 0; i < 720; i++) {
            const a = i / 720 * TAU;
            const degree = i / 2;
            const major10 = i % 20 === 0;
            const degreeMark = i % 2 === 0;
            const fiveDegree = i % 10 === 0;
            const len = major10 ? 0.25 : fiveDegree ? 0.18 : degreeMark ? 0.118 : 0.07;
            const width = major10 ? 0.019 : fiveDegree ? 0.014 : degreeMark ? 0.01 : 0.007;
            const r = 2.0 - len / 2;
            const color = major10 ? ink : fiveDegree ? scaleInk : degreeMark ? scaleInk : tealMark;
            b.box([Math.cos(a) * r, 0.352, Math.sin(a) * r], [len, 0.022, width], color, [0, -a, 0]);
            if (major10) {
                const dotR = 1.76;
                b.cylinder([Math.cos(a) * dotR, 0.376, Math.sin(a) * dotR], 0.018, 0.014, 10, ink);
            }
            if (degree === 0 || degree === 359.5) {
                b.box([Math.cos(a) * 1.84, 0.378, Math.sin(a) * 1.84], [0.34, 0.028, 0.026], [0.04, 0.45, 0.5], [0, -a, 0]);
            }
        }
    }

    function addVernierScale(b, centerAngle, radius, y, color) {
        const span = 29 / 720 * TAU;
        addSector(b, 0, centerAngle - span * 1.28, centerAngle + span * 1.28, radius + 0.1, y - 0.014, [0.12, 0.2, 0.21]);
        for (let i = 0; i <= 30; i++) {
            const a = centerAngle - span + (span * 2) * (i / 30);
            const major = i % 5 === 0 || i === 30;
            const len = major ? 0.17 : 0.095;
            const r = radius - len / 2;
            b.box([Math.cos(a) * r, y, Math.sin(a) * r], [len, 0.018, major ? 0.018 : 0.01], color, [0, -a, 0]);
        }
        b.box([Math.cos(centerAngle) * (radius - 0.08), y + 0.014, Math.sin(centerAngle) * (radius - 0.08)], [0.23, 0.026, 0.028], color, [0, -centerAngle, 0]);
    }

    function addSector(b, center, startAngle, endAngle, radius, y, color, innerRatio = 0.28) {
        const origin = Array.isArray(center) ? center : [0, 0, 0];
        const steps = 42;
        const inner = radius * innerRatio;
        for (let i = 0; i < steps; i++) {
            const a0 = startAngle + (endAngle - startAngle) * (i / steps);
            const a1 = startAngle + (endAngle - startAngle) * ((i + 1) / steps);
            const p0 = [Math.cos(a0) * inner, y, Math.sin(a0) * inner];
            const p1 = [Math.cos(a1) * inner, y, Math.sin(a1) * inner];
            const p2 = [Math.cos(a1) * radius, y, Math.sin(a1) * radius];
            const p3 = [Math.cos(a0) * radius, y, Math.sin(a0) * radius];
            b.triangle(add(origin, p0), add(origin, p1), add(origin, p2), color);
            b.triangle(add(origin, p0), add(origin, p2), add(origin, p3), color);
        }
    }

    function addKnurledScrew(b, center, yaw, dark, metal) {
        const dir = [Math.cos(yaw), 0, Math.sin(yaw)];
        const side = [-Math.sin(yaw), 0, Math.cos(yaw)];
        b.cylinderBetween(add(center, scale(dir, -0.14)), add(center, scale(dir, 0.18)), 0.055, 18, dark);
        b.cylinderBetween(add(center, scale(dir, 0.18)), add(center, scale(dir, 0.3)), 0.085, 22, metal);
        for (let i = 0; i < 12; i++) {
            const offset = -0.042 + i * 0.0075;
            b.cylinderBetween(
                add(add(center, scale(dir, 0.245)), scale(side, offset)),
                add(add(center, scale(dir, 0.245)), scale(side, offset + 0.002)),
                0.091,
                8,
                dark
            );
        }
    }

    function addDialLabel(b, text, angle, radius, size, color) {
        const tangent = [-Math.sin(angle), 0, Math.cos(angle)];
        const radial = [Math.cos(angle), 0, Math.sin(angle)];
        const total = (text.length - 1) * size * 0.42;
        const base = [radial[0] * radius, 0.418, radial[2] * radius];

        for (let i = 0; i < text.length; i++) {
            const offset = (i * size * 0.42) - total / 2;
            addSevenSegmentDigit(b, text[i], add(base, scale(tangent, offset)), angle, size, color);
        }
    }

    function addSevenSegmentDigit(b, digit, center, angle, size, color) {
        const patterns = {
            "0": "abcedf",
            "1": "bc",
            "2": "abged",
            "3": "abgcd",
            "4": "fgbc",
            "5": "afgcd",
            "6": "afgecd",
            "7": "abc",
            "8": "abcdefg",
            "9": "abfgcd"
        };
        const active = patterns[digit] || "";
        const tangent = [-Math.sin(angle), 0, Math.cos(angle)];
        const radial = [Math.cos(angle), 0, Math.sin(angle)];
        const rot = [0, -angle - Math.PI / 2, 0];
        const t = size * 0.08;
        const long = size * 0.34;
        const tall = size * 0.26;
        const segs = {
            a: [0, 0.33, long, t],
            g: [0, 0, long, t],
            d: [0, -0.33, long, t],
            b: [0.18, 0.17, t, tall],
            c: [0.18, -0.17, t, tall],
            f: [-0.18, 0.17, t, tall],
            e: [-0.18, -0.17, t, tall]
        };

        for (const key of active) {
            const [tx, rz, sx, sz] = segs[key];
            const p = add(add(center, scale(tangent, tx * size)), scale(radial, rz * size));
            b.box(p, [sx, 0.012, sz], color, rot);
        }
    }

    function addTelescope(b, center, yaw, length, metal, dark) {
        const dir = [Math.cos(yaw), 0, Math.sin(yaw)];
        const side = [-Math.sin(yaw), 0, Math.cos(yaw)];
        const start = add(center, scale(dir, -length / 2));
        const end = add(center, scale(dir, length / 2));
        const collar = add(center, scale(dir, length * 0.18));
        const focus = add(center, scale(dir, -length * 0.22));

        b.cylinderBetween(start, end, 0.18, 48, metal);
        b.cylinderBetween(add(start, scale(dir, -0.28)), add(start, scale(dir, 0.14)), 0.25, 48, dark);
        b.cylinderBetween(add(end, scale(dir, -0.1)), add(end, scale(dir, 0.34)), 0.27, 48, dark);
        b.cylinderBetween(add(end, scale(dir, 0.34)), add(end, scale(dir, 0.38)), 0.2, 48, [0.04, 0.22, 0.27]);
        b.cylinderBetween(add(start, scale(dir, -0.32)), add(start, scale(dir, -0.29)), 0.19, 42, [0.05, 0.24, 0.3]);
        b.cylinderBetween(add(collar, scale(dir, -0.11)), add(collar, scale(dir, 0.11)), 0.23, 48, metal);
        b.cylinderBetween(add(focus, scale(side, -0.34)), add(focus, scale(side, 0.34)), 0.045, 18, dark);
        b.cylinderBetween(add(focus, scale(side, -0.42)), add(focus, scale(side, -0.34)), 0.068, 18, dark);
        b.cylinderBetween(add(focus, scale(side, 0.34)), add(focus, scale(side, 0.42)), 0.068, 18, dark);
        b.box([center[0], center[1] - 0.32, center[2]], [length * 0.5, 0.1, 0.16], metal, [0, -yaw, 0]);
        b.box([center[0], center[1] - 0.46, center[2]], [length * 0.42, 0.08, 0.12], [0.52, 0.62, 0.61], [0, -yaw, 0]);
        b.cylinderBetween(add(center, scale(side, -0.22)), add(center, scale(side, 0.22)), 0.026, 12, dark);
    }

    function addSupport(b, center, yaw, topY, metal, dark) {
        const dir = [Math.cos(yaw), 0, Math.sin(yaw)];
        const side = [-Math.sin(yaw), 0, Math.cos(yaw)];
        const postBase = [center[0], -0.55, center[2]];
        const postTop = [center[0], topY, center[2]];
        const yoke = add(postTop, scale(dir, 0.18));

        b.cylinderBetween(postBase, postTop, 0.105, 28, metal);
        b.cylinderBetween(add(postBase, scale(dir, 0.08)), add(postTop, scale(dir, 0.08)), 0.035, 18, [0.45, 0.52, 0.51]);
        b.box([center[0] + dir[0] * 0.06, -0.58, center[2] + dir[2] * 0.06], [0.86, 0.18, 0.42], metal, [0, -yaw, 0]);
        b.box([yoke[0], topY + 0.08, yoke[2]], [0.66, 0.13, 0.24], metal, [0, -yaw, 0]);
        b.box([yoke[0] - dir[0] * 0.08, topY + 0.21, yoke[2] - dir[2] * 0.08], [0.28, 0.18, 0.28], metal, [0, -yaw, 0]);
        b.cylinderBetween([center[0], 0.08, center[2]], add(yoke, scale(side, 0.32)), 0.035, 14, metal);
        b.cylinderBetween([center[0], 0.08, center[2]], add(yoke, scale(side, -0.32)), 0.035, 14, metal);
        b.cylinderBetween(add(yoke, scale(side, -0.32)), add(yoke, scale(side, 0.32)), 0.03, 14, dark);
    }

    class MeshBuilder {
        constructor() {
            this.data = [];
        }

        pushVertex(p, n, c) {
            this.data.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2]);
        }

        triangle(a, b, c, color) {
            const n = normalize(cross(sub(b, a), sub(c, a)));
            this.pushVertex(a, n, color);
            this.pushVertex(b, n, color);
            this.pushVertex(c, n, color);
        }

        box(center, size, color, rot = [0, 0, 0]) {
            const [sx, sy, sz] = size.map(v => v / 2);
            const points = [
                [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
                [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz]
            ].map(p => add(center, rotate(p, rot)));
            const faces = [[0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7], [1, 5, 6, 2], [3, 2, 6, 7], [4, 5, 1, 0]];
            faces.forEach(([a, b, c, d]) => {
                this.triangle(points[a], points[b], points[c], color);
                this.triangle(points[a], points[c], points[d], color);
            });
        }

        lineBox(center, size, color) {
            this.box(center, size, color);
        }

        cylinder(center, radius, height, segments, color, rot = [0, 0, 0]) {
            const top = [];
            const bottom = [];
            for (let i = 0; i < segments; i++) {
                const a = i / segments * TAU;
                const p1 = rotate([Math.cos(a) * radius, height / 2, Math.sin(a) * radius], rot);
                const p2 = rotate([Math.cos(a) * radius, -height / 2, Math.sin(a) * radius], rot);
                top.push(add(center, p1));
                bottom.push(add(center, p2));
            }
            const ct = add(center, rotate([0, height / 2, 0], rot));
            const cb = add(center, rotate([0, -height / 2, 0], rot));
            for (let i = 0; i < segments; i++) {
                const j = (i + 1) % segments;
                this.triangle(bottom[i], bottom[j], top[j], color);
                this.triangle(bottom[i], top[j], top[i], color);
                this.triangle(ct, top[i], top[j], color);
                this.triangle(cb, bottom[j], bottom[i], color);
            }
        }

        cylinderBetween(start, end, radius, segments, color) {
            const axis = sub(end, start);
            const length = Math.hypot(axis[0], axis[1], axis[2]);
            if (length < 0.0001) return;

            const w = [axis[0] / length, axis[1] / length, axis[2] / length];
            const ref = Math.abs(w[1]) < 0.92 ? [0, 1, 0] : [1, 0, 0];
            const u = normalize(cross(ref, w));
            const v = cross(w, u);
            const startRing = [];
            const endRing = [];

            for (let i = 0; i < segments; i++) {
                const a = i / segments * TAU;
                const radial = add(scale(u, Math.cos(a) * radius), scale(v, Math.sin(a) * radius));
                startRing.push(add(start, radial));
                endRing.push(add(end, radial));
            }

            for (let i = 0; i < segments; i++) {
                const j = (i + 1) % segments;
                this.triangle(startRing[i], startRing[j], endRing[j], color);
                this.triangle(startRing[i], endRing[j], endRing[i], color);
                this.triangle(end, endRing[i], endRing[j], color);
                this.triangle(start, startRing[j], startRing[i], color);
            }
        }

        build() {
            return {
                vertices: new Float32Array(this.data),
                count: this.data.length / 9
            };
        }
    }

    const vertexShaderSource = `
        attribute vec3 aPosition;
        attribute vec3 aNormal;
        attribute vec3 aColor;
        uniform mat4 uModel;
        uniform mat4 uViewProj;
        uniform mat4 uNormalMatrix;
        varying vec3 vNormal;
        varying vec3 vColor;
        varying vec3 vWorld;
        void main() {
            vec4 world = uModel * vec4(aPosition, 1.0);
            vWorld = world.xyz;
            vNormal = normalize((uNormalMatrix * vec4(aNormal, 0.0)).xyz);
            vColor = aColor;
            gl_Position = uViewProj * world;
        }
    `;

    const fragmentShaderSource = `
        precision highp float;
        varying vec3 vNormal;
        varying vec3 vColor;
        varying vec3 vWorld;
        uniform vec3 uLightA;
        uniform vec3 uLightB;
        uniform vec3 uCamera;
        uniform float uTime;
        uniform float uZoomPulse;
        void main() {
            vec3 n = normalize(vNormal);
            vec3 viewDir = normalize(uCamera - vWorld);
            float a = max(dot(n, normalize(uLightA)), 0.0);
            float b = max(dot(n, normalize(uLightB)), 0.0);
            float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 2.4);
            float scan = smoothstep(0.018, 0.0, abs(fract(vWorld.x * 0.18 + uTime * 0.18) - 0.5));
            float lampGlow = 1.0 - smoothstep(0.0, 1.2, distance(vWorld, vec3(0.08, 1.34, 0.08)));
            float dialSheen = smoothstep(0.25, 0.55, vWorld.y) * (1.0 - smoothstep(1.95, 2.25, length(vWorld.xz)));
            vec3 color = vColor * (0.22 + a * 0.72 + b * 0.28);
            color += vec3(0.12, 0.38, 0.42) * fresnel;
            color += vec3(0.18, 0.62, 0.64) * scan * 0.055;
            color += vec3(1.0, 0.48, 0.12) * lampGlow * 0.2;
            color += vec3(0.12, 0.52, 0.55) * dialSheen * fresnel * 0.14;
            color += vec3(0.12, 0.5, 0.54) * uZoomPulse * fresnel * 0.42;
            gl_FragColor = vec4(color, 1.0);
        }
    `;

    function createProgram(gl, vsSource, fsSource) {
        const vs = compile(gl, gl.VERTEX_SHADER, vsSource);
        const fs = compile(gl, gl.FRAGMENT_SHADER, fsSource);
        const program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            throw new Error(gl.getProgramInfoLog(program) || "WebGL program link failed");
        }
        return program;
    }

    function compile(gl, type, source) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            throw new Error(gl.getShaderInfoLog(shader) || "WebGL shader compile failed");
        }
        return shader;
    }

    function mat4Identity() {
        return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    }

    function mat4Perspective(fovy, aspect, near, far) {
        const f = 1 / Math.tan(fovy / 2);
        const nf = 1 / (near - far);
        return new Float32Array([
            f / aspect, 0, 0, 0,
            0, f, 0, 0,
            0, 0, (far + near) * nf, -1,
            0, 0, 2 * far * near * nf, 0
        ]);
    }

    function mat4LookAt(eye, center, up) {
        const z = normalize(sub(eye, center));
        const x = normalize(cross(up, z));
        const y = cross(z, x);
        return new Float32Array([
            x[0], y[0], z[0], 0,
            x[1], y[1], z[1], 0,
            x[2], y[2], z[2], 0,
            -dot(x, eye), -dot(y, eye), -dot(z, eye), 1
        ]);
    }

    function mat4Multiply(out, a, b) {
        const r = new Float32Array(16);
        for (let row = 0; row < 4; row++) {
            for (let col = 0; col < 4; col++) {
                r[col * 4 + row] =
                    a[0 * 4 + row] * b[col * 4 + 0] +
                    a[1 * 4 + row] * b[col * 4 + 1] +
                    a[2 * 4 + row] * b[col * 4 + 2] +
                    a[3 * 4 + row] * b[col * 4 + 3];
            }
        }
        out.set(r);
    }

    function rotate(p, r) {
        let [x, y, z] = p;
        const [rx, ry, rz] = r;
        let c = Math.cos(rx), s = Math.sin(rx);
        [y, z] = [y * c - z * s, y * s + z * c];
        c = Math.cos(ry); s = Math.sin(ry);
        [x, z] = [x * c + z * s, -x * s + z * c];
        c = Math.cos(rz); s = Math.sin(rz);
        [x, y] = [x * c - y * s, x * s + y * c];
        return [x, y, z];
    }

    function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
    function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
    function scale(v, s) { return [v[0] * s, v[1] * s, v[2] * s]; }
    function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
    function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
    function normalize(v) {
        const l = Math.hypot(v[0], v[1], v[2]) || 1;
        return [v[0] / l, v[1] / l, v[2] / l];
    }
    function clamp(v, min, max) { return Math.min(max, Math.max(min, v)); }

    function drawFallback(canvas) {
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const draw = () => {
            const rect = canvas.getBoundingClientRect();
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            canvas.width = Math.max(1, Math.floor(rect.width * dpr));
            canvas.height = Math.max(1, Math.floor(rect.height * dpr));
            ctx.fillStyle = "#07131f";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.fillStyle = "#8ecfd3";
            ctx.font = `${18 * dpr}px Microsoft YaHei UI, sans-serif`;
            ctx.fillText("3D 展示模块加载中", 32 * dpr, 48 * dpr);
        };
        draw();
        window.addEventListener("resize", draw);
    }

    window.SpectrometerShowcase = { mount };
})();
