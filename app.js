/**
 * LQR Inverted Pendulum Lab - Main Application
 * Real-time physics simulation using RK4 and online Discrete LQR DARE solving.
 */

// ==========================================
// 1. Core Matrix Math Library (4x4)
// ==========================================

function matZeros(rows, cols) {
    let m = [];
    for (let r = 0; r < rows; r++) {
        m.push(new Float64Array(cols));
    }
    return m;
}

function matEye(n) {
    let m = matZeros(n, n);
    for (let i = 0; i < n; i++) {
        m[i][i] = 1.0;
    }
    return m;
}

function matCopy(A) {
    let rows = A.length;
    let cols = A[0].length;
    let B = matZeros(rows, cols);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            B[r][c] = A[r][c];
        }
    }
    return B;
}

function matAdd(A, B) {
    let rows = A.length;
    let cols = A[0].length;
    let C = matZeros(rows, cols);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            C[r][c] = A[r][c] + B[r][c];
        }
    }
    return C;
}

function matSub(A, B) {
    let rows = A.length;
    let cols = A[0].length;
    let C = matZeros(rows, cols);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            C[r][c] = A[r][c] - B[r][c];
        }
    }
    return C;
}

function matMul(A, B) {
    let rA = A.length;
    let cA = A[0].length;
    let rB = B.length;
    let cB = B[0].length;
    if (cA !== rB) {
        throw new Error(`Matrix dimensions mismatch: ${cA} !== ${rB}`);
    }
    let C = matZeros(rA, cB);
    for (let i = 0; i < rA; i++) {
        for (let j = 0; j < cB; j++) {
            let sum = 0.0;
            for (let k = 0; k < cA; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum;
        }
    }
    return C;
}

function matScale(A, s) {
    let rows = A.length;
    let cols = A[0].length;
    let C = matZeros(rows, cols);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            C[r][c] = A[r][c] * s;
        }
    }
    return C;
}

function matTranspose(A) {
    let rows = A.length;
    let cols = A[0].length;
    let C = matZeros(cols, rows);
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            C[c][r] = A[r][c];
        }
    }
    return C;
}

function matInv(A) {
    let n = A.length;
    let B = [];
    for (let i = 0; i < n; i++) {
        B[i] = new Float64Array(2 * n);
        for (let j = 0; j < n; j++) {
            B[i][j] = A[i][j];
        }
        B[i][i + n] = 1.0;
    }
    for (let i = 0; i < n; i++) {
        let maxRow = i;
        for (let k = i + 1; k < n; k++) {
            if (Math.abs(B[k][i]) > Math.abs(B[maxRow][i])) {
                maxRow = k;
            }
        }
        let temp = B[i];
        B[i] = B[maxRow];
        B[maxRow] = temp;

        let pivot = B[i][i];
        if (Math.abs(pivot) < 1e-12) {
            return null; // Singular matrix
        }
        for (let j = i; j < 2 * n; j++) {
            B[i][j] /= pivot;
        }
        for (let k = 0; k < n; k++) {
            if (k === i) continue;
            let factor = B[k][i];
            for (let j = i; j < 2 * n; j++) {
                B[k][j] -= factor * B[i][j];
            }
        }
    }
    let inv = matZeros(n, n);
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            inv[i][j] = B[i][j + n];
        }
    }
    return inv;
}

function matNormDiff(A, B) {
    let rows = A.length;
    let cols = A[0].length;
    let sum = 0.0;
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            let diff = A[r][c] - B[r][c];
            sum += diff * diff;
        }
    }
    return Math.sqrt(sum);
}

// ==========================================
// 2. High-Performance Oscilloscope Charts
// ==========================================

class ScrollingChart {
    constructor(canvasId, color, minVal, maxVal, refVal = 0.0) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');
        this.color = color;
        this.minVal = minVal;
        this.maxVal = maxVal;
        this.refVal = refVal;
        
        this.bufferSize = 250;
        this.buffer = new Float32Array(this.bufferSize);
        this.head = 0;
        this.count = 0;
        
        // Auto-sizing
        this.resize();
        window.addEventListener('resize', () => this.resize());
    }

    resize() {
        const rect = this.canvas.parentElement.getBoundingClientRect();
        this.canvas.width = rect.width;
        this.canvas.height = rect.height;
    }

    add(val) {
        this.buffer[this.head] = val;
        this.head = (this.head + 1) % this.bufferSize;
        if (this.count < this.bufferSize) {
            this.count++;
        }
    }

    reset() {
        this.buffer.fill(0);
        this.head = 0;
        this.count = 0;
    }

    draw() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);

        if (this.count < 2) return;

        // Auto-scale dynamically if state exceeds fixed bounds
        let currentMin = this.minVal;
        let currentMax = this.maxVal;
        
        for (let i = 0; i < this.count; i++) {
            if (this.buffer[i] < currentMin) currentMin = this.buffer[i] - 0.1 * Math.abs(this.buffer[i]);
            if (this.buffer[i] > currentMax) currentMax = this.buffer[i] + 0.1 * Math.abs(this.buffer[i]);
        }
        
        // Prevent singular scaling
        if (currentMax === currentMin) {
            currentMax += 1.0;
            currentMin -= 1.0;
        }

        const mapY = (val) => {
            return h - 10 - ((val - currentMin) / (currentMax - currentMin)) * (h - 20);
        };

        // Draw horizontal grid lines and labels
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
        ctx.lineWidth = 1;
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.fillStyle = '#6b7280';
        
        const levels = [currentMin, (currentMin + currentMax) / 2, currentMax];
        levels.forEach(val => {
            let y = mapY(val);
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
            ctx.fillText(val.toFixed(2), 5, y - 3);
        });

        // Draw reference baseline (e.g. 0.0)
        if (this.refVal >= currentMin && this.refVal <= currentMax) {
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.moveTo(0, mapY(this.refVal));
            ctx.lineTo(w, mapY(this.refVal));
            ctx.stroke();
            ctx.setLineDash([]);
        }

        // Draw rolling trace
        ctx.strokeStyle = this.color;
        ctx.lineWidth = 2;
        ctx.shadowBlur = 4;
        ctx.shadowColor = this.color;
        ctx.beginPath();

        let startIndex = (this.head - this.count + this.bufferSize) % this.bufferSize;
        
        for (let i = 0; i < this.count; i++) {
            let idx = (startIndex + i) % this.bufferSize;
            let val = this.buffer[idx];
            let x = (i / (this.bufferSize - 1)) * w;
            let y = mapY(val);

            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        }
        ctx.stroke();
        ctx.shadowBlur = 0; // Reset
    }
}

// ==========================================
// 3. Main Inverted Pendulum Simulator
// ==========================================

class LQRInvertedPendulum {
    constructor() {
        // Physical Constants
        this.M = 1.0;     // Cart mass (kg)
        this.m = 0.2;     // Pendulum mass (kg)
        this.L = 1.0;     // Pendulum length (m)
        this.g = 9.81;    // Gravity (m/s^2)

        // States: [x, x_dot, theta, theta_dot]
        // Note: theta = 0 is straight up, rotating clockwise is positive
        this.state = new Float64Array([0.0, 0.0, 0.1, 0.0]); // small initial displacement
        
        // Control weights
        this.qx = 10.0;
        this.qdx = 1.0;
        this.qth = 100.0;
        this.qthd = 10.0;
        this.R = 0.01;

        // Controller Gain
        this.K = new Float64Array(4); // [k1, k2, k3, k4]
        this.kfeasible = true;

        // Noise
        this.sensorNoise = 0.0;

        // Timestep setup
        this.dt = 0.004; // Physics tick rate (250 Hz)
        this.time = 0.0;

        // Perturbations
        this.periodicImpulses = false;
        this.impulseMag = 5.0;
        this.impulsePeriod = 3.0;
        this.lastImpulseTime = 0.0;

        // Control Inputs
        this.u_control = 0.0;
        this.u_external = 0.0;
        this.u_force_arrow_duration = 0;
        this.u_ext_arrow_direction = 0; // -1 for left, 1 for right
        this.u_ctrl_arrow_direction = 0;

        // Pendulum tip trace trailing
        this.trail = [];
        this.maxTrailSize = 40;

        // UI & Canvas
        this.canvas = document.getElementById('simCanvas');
        this.ctx = this.canvas.getContext('2d');
        this.isPaused = false;

        // Mouse Drag States
        this.isDragging = false;
        this.dragForceX = 0;

        // Setup Scrolling Oscilloscopes
        this.chartPos = new ScrollingChart('chartPos', '#00f0ff', -1.5, 1.5, 0.0);
        this.chartAngle = new ScrollingChart('chartAngle', '#ff007f', -30.0, 30.0, 0.0);
        this.chartForce = new ScrollingChart('chartForce', '#00e676', -15.0, 15.0, 0.0);

        this.initEventListeners();
        this.resizeCanvas();
        this.recomputeLQR();

        // Start render loops
        this.lastTime = performance.now();
        this.accumulator = 0.0;
        this.loop();
    }

    initEventListeners() {
        window.addEventListener('resize', () => this.resizeCanvas());

        // Button Controls
        document.getElementById('btn-pause').addEventListener('click', () => this.togglePause());
        document.getElementById('btn-reset').addEventListener('click', () => this.resetSimulation());

        // Parameter Sliders
        const registerSlider = (id, targetField, labelId, formatFn) => {
            const slider = document.getElementById(id);
            const label = document.getElementById(labelId);
            slider.addEventListener('input', (e) => {
                let val = parseFloat(e.target.value);
                this[targetField] = val;
                label.innerText = formatFn(val);
                this.recomputeLQR();
            });
        };

        registerSlider('slider-M', 'M', 'val-M', v => `${v.toFixed(1)} kg`);
        registerSlider('slider-m', 'm', 'val-m', v => `${v.toFixed(2)} kg`);
        registerSlider('slider-L', 'L', 'val-L', v => `${v.toFixed(1)} m`);
        registerSlider('slider-g', 'g', 'val-g', v => `${v.toFixed(2)} m/s²`);

        registerSlider('slider-qx', 'qx', 'val-qx', v => v.toFixed(0));
        registerSlider('slider-qdx', 'qdx', 'val-qdx', v => v.toFixed(1));
        registerSlider('slider-qth', 'qth', 'val-qth', v => v.toFixed(0));
        registerSlider('slider-qthd', 'qthd', 'val-qthd', v => v.toFixed(0));

        // R is logarithmic
        const sliderR = document.getElementById('slider-R');
        const labelR = document.getElementById('val-R');
        sliderR.addEventListener('input', (e) => {
            let logR = parseFloat(e.target.value);
            this.R = Math.pow(10, logR);
            labelR.innerText = this.R.toFixed(4);
            this.recomputeLQR();
        });

        // Impulses & Noise
        document.getElementById('toggle-periodic').addEventListener('change', (e) => {
            this.periodicImpulses = e.target.checked;
        });

        registerSlider('slider-impulse', 'impulseMag', 'val-impulse', v => `${v.toFixed(1)} N`);
        registerSlider('slider-period', 'impulsePeriod', 'val-period', v => `${v.toFixed(1)}s`);
        registerSlider('slider-noise', 'sensorNoise', 'val-noise', v => v.toFixed(3));

        // Perturbation Buttons
        document.getElementById('kick-left').addEventListener('click', () => this.applyCartImpulse(-1));
        document.getElementById('kick-right').addEventListener('click', () => this.applyCartImpulse(1));
        document.getElementById('kick-pend-left').addEventListener('click', () => this.applyPendulumImpulse(-0.3));
        document.getElementById('kick-pend-right').addEventListener('click', () => this.applyPendulumImpulse(0.3));

        // Interactive Mouse Dragging on Pendulum Tip
        this.canvas.addEventListener('mousedown', (e) => this.handleMouseDown(e));
        window.addEventListener('mousemove', (e) => this.handleMouseMove(e));
        window.addEventListener('mouseup', () => this.handleMouseUp());

        // Setup Tab Navigation
        const tabs = document.querySelectorAll('.tab-btn');
        tabs.forEach(tab => {
            tab.addEventListener('click', () => {
                tabs.forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                
                const targetTab = tab.getAttribute('data-tab');
                document.querySelectorAll('.tab-content').forEach(content => {
                    content.classList.remove('active');
                });
                document.getElementById(targetTab).classList.add('active');
            });
        });

        // Setup Challenge Scenario loaders
        const challengeButtons = document.querySelectorAll('[data-challenge]');
        challengeButtons.forEach(btn => {
            btn.addEventListener('click', () => {
                const scenario = btn.getAttribute('data-challenge');
                this.loadChallengeScenario(scenario);
            });
        });
    }

    resizeCanvas() {
        const rect = this.canvas.parentElement.getBoundingClientRect();
        this.canvas.width = rect.width;
        this.canvas.height = rect.height;
    }

    // ==========================================
    // 4. Online Riccati & LQR Computation
    // ==========================================
    
    recomputeLQR() {
        const M = this.M;
        const m = this.m;
        const L = this.L;
        const g = this.g;

        // Continuous State-Space Matrices A and B
        // A is 4x4, B is 4x1
        // States: [x, x_dot, theta, theta_dot]^T
        let A = matZeros(4, 4);
        A[0][1] = 1.0;
        A[1][2] = (m * g) / M;
        A[2][3] = 1.0;
        A[3][2] = ((M + m) * g) / (M * L);

        let B = matZeros(4, 1);
        B[1][0] = 1.0 / M;
        B[3][0] = 1.0 / (M * L);

        // Control loop timestep is dt
        const dt = this.dt;

        // Discretization using Taylor Series Expansion (2nd order)
        // Ad = I + A * dt + 0.5 * A^2 * dt^2
        let Ad = matAdd(matEye(4), matScale(A, dt));
        let A2 = matMul(A, A);
        Ad = matAdd(Ad, matScale(A2, 0.5 * dt * dt));

        // Bd = B * dt + 0.5 * A * B * dt^2
        let Bd = matAdd(matScale(B, dt), matScale(matMul(A, B), 0.5 * dt * dt));

        // Discrete Cost Weights (integrated over timestep)
        // Qd = Q * dt
        let Qd = matZeros(4, 4);
        Qd[0][0] = this.qx * dt;
        Qd[1][1] = this.qdx * dt;
        Qd[2][2] = this.qth * dt;
        Qd[3][3] = this.qthd * dt;

        // Rd = R * dt
        let Rd = this.R * dt;

        // Solve Discrete Algebraic Riccati Equation (DARE) using SDA doubling algorithm
        let P = this.solveDARE(Ad, Bd, Qd, Rd);
        
        if (P) {
            // Compute Gain Vector: K = (R_d + B_d^T P B_d)^-1 * B_d^T * P * A_d
            // B_d^T is 1x4, P is 4x4 => BtP is 1x4
            let BtP = new Float64Array(4);
            for (let j = 0; j < 4; j++) {
                let sum = 0.0;
                for (let i = 0; i < 4; i++) {
                    sum += Bd[i][0] * P[i][j];
                }
                BtP[j] = sum;
            }

            // BtPB = BtP * B_d => 1x1 scalar
            let BtPB = 0.0;
            for (let i = 0; i < 4; i++) {
                BtPB += BtP[i] * Bd[i][0];
            }

            // Scalar divisor
            let divisor = Rd + BtPB;
            
            if (Math.abs(divisor) > 1e-12) {
                // Compute gain vector elements
                for (let j = 0; j < 4; j++) {
                    let sum = 0.0;
                    for (let i = 0; i < 4; i++) {
                        sum += BtP[i] * Ad[i][j];
                    }
                    this.K[j] = sum / divisor;
                }
                this.kfeasible = true;
                
                // Update UI badge
                document.getElementById('k-matrix').innerText = 
                    `[${this.K[0].toFixed(2)}, ${this.K[1].toFixed(2)}, ${this.K[2].toFixed(2)}, ${this.K[3].toFixed(2)}]`;
                
                const statusBadge = document.getElementById('system-status');
                statusBadge.innerText = "Stable (LQR Active)";
                statusBadge.className = "status-value status-active";
                return;
            }
        }

        // Failure Fallback
        this.kfeasible = false;
        this.K.fill(0.0);
        document.getElementById('k-matrix').innerText = "[Infeasible]";
        const statusBadge = document.getElementById('system-status');
        statusBadge.innerText = "Infeasible Configuration";
        statusBadge.className = "status-value";
        statusBadge.style.color = "var(--accent-pink)";
    }

    solveDARE(Ad, Bd, Qd, Rd) {
        // Discretized System DARE Solver via SDA Doubling Algorithm
        // Initializing matrices
        let G = matZeros(4, 4);
        let invR = 1.0 / Rd;
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                G[r][c] = Bd[r][0] * invR * Bd[c][0];
            }
        }

        let H = matCopy(Qd);
        let A = matCopy(Ad);
        let identity = matEye(4);

        let maxIter = 80;
        let eps = 1e-13;
        let P = null;

        for (let iter = 0; iter < maxIter; iter++) {
            // W = I + G * H
            let GH = matMul(G, H);
            let W = matAdd(identity, GH);
            let Winv = matInv(W);
            
            if (!Winv) {
                return null; // Singular matrix
            }

            // A_next = A * Winv * A
            let AWinv = matMul(A, Winv);
            let Anext = matMul(AWinv, A);

            // G_next = G + A * Winv * G * A^T
            let AWinvG = matMul(AWinv, G);
            let AT = matTranspose(A);
            let Gnext = matAdd(G, matMul(AWinvG, AT));

            // H_next = H + A^T * H * Winv * A
            let ATH = matMul(AT, H);
            let ATHWinv = matMul(ATH, Winv);
            let Hnext = matAdd(H, matMul(ATHWinv, A));

            // Convergence check
            let diff = matNormDiff(Hnext, H);
            
            A = Anext;
            G = Gnext;
            H = Hnext;

            if (diff < eps) {
                P = H;
                break;
            }
        }

        return P;
    }

    // ==========================================
    // 5. Physics Engine & Integrator
    // ==========================================

    physicsDerivatives(state, u) {
        const x = state[0];
        const xdot = state[1];
        const th = state[2];
        const thdot = state[3];

        const M = this.M;
        const m = this.m;
        const L = this.L;
        const g = this.g;

        const sin_th = Math.sin(th);
        const cos_th = Math.cos(th);
        const den = M + m * sin_th * sin_th;

        if (Math.abs(den) < 1e-6) return new Float64Array([0,0,0,0]);

        // Nonlinear Equations of Motion
        const xacc = (u + m * L * sin_th * thdot * thdot - m * g * cos_th * sin_th) / den;
        const thacc = (u * cos_th + (M + m) * g * sin_th - m * L * sin_th * cos_th * thdot * thdot) / (L * den);

        return new Float64Array([xdot, xacc, thdot, thacc]);
    }

    physicsStep(dt) {
        // Apply dynamic periodic disturbances
        if (this.periodicImpulses) {
            if (this.time - this.lastImpulseTime >= this.impulsePeriod) {
                // Alternating kicks
                const dir = Math.sin(this.time * Math.PI) > 0 ? 1 : -1;
                this.applyCartImpulse(dir);
                this.lastImpulseTime = this.time;
            }
        }

        // Read states with optional Gaussian sensor noise
        let noisyState = new Float64Array(4);
        if (this.sensorNoise > 0.0) {
            for (let i = 0; i < 4; i++) {
                noisyState[i] = this.state[i] + this.generateGaussianNoise(0, this.sensorNoise);
            }
        } else {
            noisyState.set(this.state);
        }

        // LQR Controller Actuation
        if (this.kfeasible) {
            // u = -K * x
            // State vector elements: [x, x_dot, theta, theta_dot]
            this.u_control = -(this.K[0] * noisyState[0] + 
                               this.K[1] * noisyState[1] + 
                               this.K[2] * noisyState[2] + 
                               this.K[3] * noisyState[3]);
        } else {
            this.u_control = 0.0;
        }

        // Apply external disturbances (mouse drag + impulse + keys)
        let totalForce = this.u_control + this.u_external;
        if (this.isDragging) {
            totalForce += this.dragForceX;
        }

        // RK4 Integration
        const S = this.state;
        const k1 = this.physicsDerivatives(S, totalForce);

        let S2 = new Float64Array([
            S[0] + 0.5 * dt * k1[0],
            S[1] + 0.5 * dt * k1[1],
            S[2] + 0.5 * dt * k1[2],
            S[3] + 0.5 * dt * k1[3]
        ]);
        const k2 = this.physicsDerivatives(S2, totalForce);

        let S3 = new Float64Array([
            S[0] + 0.5 * dt * k2[0],
            S[1] + 0.5 * dt * k2[1],
            S[2] + 0.5 * dt * k2[2],
            S[3] + 0.5 * dt * k2[3]
        ]);
        const k3 = this.physicsDerivatives(S3, totalForce);

        let S4 = new Float64Array([
            S[0] + dt * k3[0],
            S[1] + dt * k3[1],
            S[2] + dt * k3[2],
            S[3] + dt * k3[3]
        ]);
        const k4 = this.physicsDerivatives(S4, totalForce);

        for (let i = 0; i < 4; i++) {
            this.state[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }

        // Dampen track borders so the cart does not run off the screen infinitely
        const borderLimit = 2.4;
        if (this.state[0] > borderLimit) {
            this.state[0] = borderLimit;
            this.state[1] = -Math.abs(this.state[1]) * 0.1; // soft bounce
        } else if (this.state[0] < -borderLimit) {
            this.state[0] = -borderLimit;
            this.state[1] = Math.abs(this.state[1]) * 0.1;
        }

        // Accumulate simulation time
        this.time += dt;

        // Exponential decay of transient visual impulse overlays
        if (Math.abs(this.u_external) > 0.01) {
            this.u_external *= Math.exp(-4.0 * dt);
        } else {
            this.u_external = 0.0;
        }

        if (this.u_force_arrow_duration > 0) {
            this.u_force_arrow_duration -= dt;
        }
    }

    generateGaussianNoise(mean, stdDev) {
        // Box-Muller transform
        let u1 = Math.random();
        let u2 = Math.random();
        // Prevent log(0)
        if (u1 === 0) u1 = 0.0001;
        let z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
        return z * stdDev + mean;
    }

    // ==========================================
    // 6. Interactive User Perturbations
    // ==========================================

    applyCartImpulse(direction) {
        this.u_external = direction * this.impulseMag;
        this.u_force_arrow_duration = 0.4;
        this.u_ext_arrow_direction = direction > 0 ? 1 : -1;
    }

    applyPendulumImpulse(angularImpulse) {
        this.state[3] += angularImpulse; // directly kick angular velocity
    }

    // ==========================================
    // 7. Interactive Mouse Grabbing Interface
    // ==========================================

    getMousePos(canvas, evt) {
        const rect = canvas.getBoundingClientRect();
        return {
            x: evt.clientX - rect.left,
            y: evt.clientY - rect.top
        };
    }

    handleMouseDown(e) {
        const mouse = this.getMousePos(this.canvas, e);
        const w = this.canvas.width;
        const h = this.canvas.height;

        // Physics scale mapping
        const trackY = h * 0.65;
        const metersToPixels = w / 6.0;
        const cartX = w / 2.0 + this.state[0] * metersToPixels;
        
        // Pendulum tip coordinates
        const theta = this.state[2];
        const tipX = cartX + this.L * Math.sin(theta) * metersToPixels;
        const tipY = trackY - this.L * Math.cos(theta) * metersToPixels;

        // Circle distance detection (radius ~25 pixels tolerance)
        const dx = mouse.x - tipX;
        const dy = mouse.y - tipY;
        const dist = Math.sqrt(dx * dx + dy * dy);

        if (dist < 28) {
            this.isDragging = true;
            this.isPaused = false;
            document.getElementById('btn-pause').innerHTML = '<i class="fa-solid fa-pause"></i> Pause';
        }
    }

    handleMouseMove(e) {
        if (!this.isDragging) return;

        const mouse = this.getMousePos(this.canvas, e);
        const w = this.canvas.width;
        const metersToPixels = w / 6.0;
        const cartX = w / 2.0 + this.state[0] * metersToPixels;
        
        // Calculate physics force based on distance from pendulum tip to cursor
        // Force acts like a linear spring pulling the pendulum tip to the mouse
        const theta = this.state[2];
        const tipX = cartX + this.L * Math.sin(theta) * metersToPixels;
        
        const deltaMeters = (mouse.x - tipX) / metersToPixels;
        
        // Horizontal proportional spring force
        this.dragForceX = deltaMeters * 35.0; // 35 N/m equivalent stiffness
    }

    handleMouseUp() {
        this.isDragging = false;
        this.dragForceX = 0;
    }

    // ==========================================
    // 8. Scenario / Preset Loader
    // ==========================================

    loadChallengeScenario(scenario) {
        this.resetSimulation();

        // Preset parameters
        switch(scenario) {
            case 'featherweight':
                this.updateUIParameters(1.5, 0.03, 1.0, 9.81, 10.0, 1.0, 100.0, 10.0, -2.0, 0.0);
                break;
            case 'goliath':
                // Goliath mass m = 0.8 kg
                this.updateUIParameters(1.0, 0.80, 1.0, 9.81, 20.0, 1.0, 250.0, 30.0, -1.0, 0.0);
                break;
            case 'moon':
                // Moon gravity = 1.62
                this.updateUIParameters(1.0, 0.20, 1.2, 1.62, 10.0, 2.0, 80.0, 20.0, -2.0, 0.0);
                break;
            case 'noisy':
                // High sensor noise
                this.updateUIParameters(1.0, 0.30, 1.0, 9.81, 5.0, 0.5, 100.0, 5.0, -1.5, 0.04);
                break;
        }

        this.recomputeLQR();
    }

    updateUIParameters(M, m, L, g, qx, qdx, qth, qthd, logR, noise) {
        this.M = M;
        this.m = m;
        this.L = L;
        this.g = g;
        this.qx = qx;
        this.qdx = qdx;
        this.qth = qth;
        this.qthd = qthd;
        this.R = Math.pow(10, logR);
        this.sensorNoise = noise;

        // Set inputs
        document.getElementById('slider-M').value = M;
        document.getElementById('val-M').innerText = `${M.toFixed(1)} kg`;

        document.getElementById('slider-m').value = m;
        document.getElementById('val-m').innerText = `${m.toFixed(2)} kg`;

        document.getElementById('slider-L').value = L;
        document.getElementById('val-L').innerText = `${L.toFixed(1)} m`;

        document.getElementById('slider-g').value = g;
        document.getElementById('val-g').innerText = `${g.toFixed(2)} m/s²`;

        document.getElementById('slider-qx').value = qx;
        document.getElementById('val-qx').innerText = qx.toFixed(0);

        document.getElementById('slider-qdx').value = qdx;
        document.getElementById('val-qdx').innerText = qdx.toFixed(1);

        document.getElementById('slider-qth').value = qth;
        document.getElementById('val-qth').innerText = qth.toFixed(0);

        document.getElementById('slider-qthd').value = qthd;
        document.getElementById('val-qthd').innerText = qthd.toFixed(0);

        document.getElementById('slider-R').value = logR;
        document.getElementById('val-R').innerText = this.R.toFixed(4);

        document.getElementById('slider-noise').value = noise;
        document.getElementById('val-noise').innerText = noise.toFixed(3);
    }

    // ==========================================
    // 9. Graphics Render Loop
    // ==========================================

    togglePause() {
        this.isPaused = !this.isPaused;
        const btn = document.getElementById('btn-pause');
        if (this.isPaused) {
            btn.innerHTML = '<i class="fa-solid fa-play"></i> Resume';
            btn.className = "btn btn-cyan btn-active";
        } else {
            btn.innerHTML = '<i class="fa-solid fa-pause"></i> Pause';
            btn.className = "btn btn-cyan";
            this.lastTime = performance.now(); // avoid timestep jumps
        }
    }

    resetSimulation() {
        this.state.set([0.0, 0.0, 0.2, 0.0]); // set small tilt
        this.time = 0.0;
        this.u_control = 0.0;
        this.u_external = 0.0;
        this.lastImpulseTime = 0.0;
        this.trail = [];
        this.chartPos.reset();
        this.chartAngle.reset();
        this.chartForce.reset();
    }

    drawTrack(trackY, w) {
        const ctx = this.ctx;
        
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(0, trackY);
        ctx.lineTo(w, trackY);
        ctx.stroke();

        // Draw track vertical dashes
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.lineWidth = 1;
        const metersToPixels = w / 6.0;
        for (let xMeters = -2.5; xMeters <= 2.5; xMeters += 0.5) {
            let xPix = w / 2.0 + xMeters * metersToPixels;
            ctx.beginPath();
            ctx.moveTo(xPix, trackY - 10);
            ctx.lineTo(xPix, trackY + 10);
            ctx.stroke();
            
            // Draw numerical positions
            ctx.fillStyle = '#4b5563';
            ctx.font = '9px "JetBrains Mono", monospace';
            ctx.textAlign = 'center';
            ctx.fillText(`${xMeters.toFixed(1)}m`, xPix, trackY + 24);
        }
    }

    drawSimulation() {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;

        ctx.fillStyle = '#040711';
        ctx.fillRect(0, 0, w, h);

        const trackY = h * 0.65;
        this.drawTrack(trackY, w);

        const metersToPixels = w / 6.0;
        const cartX = w / 2.0 + this.state[0] * metersToPixels;
        
        // Cart dimensions
        const cartW = 100;
        const cartH = 45;

        // Pendulum tip coordinates
        const theta = this.state[2];
        const tipX = cartX + this.L * Math.sin(theta) * metersToPixels;
        const tipY = trackY - this.L * Math.cos(theta) * metersToPixels;

        // Add to trailing trace
        if (!this.isPaused) {
            this.trail.push({ x: tipX, y: tipY });
            if (this.trail.length > this.maxTrailSize) {
                this.trail.shift();
            }
        }

        // Draw Pendulum tip path trail (alpha fade out)
        if (this.trail.length > 1) {
            ctx.lineWidth = 2.5;
            for (let i = 1; i < this.trail.length; i++) {
                let alpha = (i / this.trail.length) * 0.35;
                ctx.strokeStyle = `rgba(255, 0, 127, ${alpha})`;
                ctx.beginPath();
                ctx.moveTo(this.trail[i - 1].x, this.trail[i - 1].y);
                ctx.lineTo(this.trail[i].x, this.trail[i].y);
                ctx.stroke();
            }
        }

        // Draw Control & External Force Vector Arrows on the Cart Center
        let forceScale = 4.0; // scale in pixels/Newton
        let totalActiveForce = this.u_control + this.u_external + (this.isDragging ? this.dragForceX : 0.0);
        
        if (Math.abs(totalActiveForce) > 0.5) {
            ctx.shadowBlur = 8;
            
            // Draw Control force (emerald green)
            if (Math.abs(this.u_control) > 0.5) {
                ctx.strokeStyle = 'rgba(0, 230, 118, 0.8)';
                ctx.fillStyle = 'rgba(0, 230, 118, 0.8)';
                ctx.shadowColor = '#00e676';
                ctx.lineWidth = 3;
                let arrowW = this.u_control * forceScale;
                this.drawArrow(cartX, trackY, cartX + arrowW, trackY);
            }
            
            // Draw External kick/disturb forces (orange)
            let extForce = this.u_external + (this.isDragging ? this.dragForceX : 0.0);
            if (Math.abs(extForce) > 0.5) {
                ctx.strokeStyle = 'rgba(255, 145, 0, 0.9)';
                ctx.fillStyle = 'rgba(255, 145, 0, 0.9)';
                ctx.shadowColor = '#ff9100';
                ctx.lineWidth = 3.5;
                let arrowW = extForce * forceScale;
                this.drawArrow(cartX, trackY - 20, cartX + arrowW, trackY - 20);
            }
            ctx.shadowBlur = 0; // Reset
        }

        // Draw Cart wheels
        ctx.fillStyle = 'rgba(255, 255, 255, 0.2)';
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
        ctx.lineWidth = 1.5;
        const wheelR = 12;
        [cartX - 35, cartX + 35].forEach(wheelX => {
            ctx.beginPath();
            ctx.arc(wheelX, trackY + cartH / 2 - 4, wheelR, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
            // inner axle dot
            ctx.fillStyle = 'rgba(255, 255, 255, 0.6)';
            ctx.beginPath();
            ctx.arc(wheelX, trackY + cartH / 2 - 4, 3, 0, 2 * Math.PI);
            ctx.fill();
        });

        // Draw Motorized Cart
        ctx.fillStyle = 'rgba(16, 22, 42, 0.95)';
        ctx.strokeStyle = 'var(--accent-cyan)';
        ctx.lineWidth = 2.5;
        ctx.shadowBlur = 10;
        ctx.shadowColor = 'var(--accent-cyan)';
        
        ctx.beginPath();
        // rounded rectangle border
        ctx.roundRect(cartX - cartW / 2, trackY - cartH / 2, cartW, cartH, 8);
        ctx.fill();
        ctx.stroke();
        ctx.shadowBlur = 0; // Reset

        // Draw Cart center pivot axle (brass indicator)
        ctx.fillStyle = '#ffd54f';
        ctx.strokeStyle = '#ffb300';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cartX, trackY, 8, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();

        // Draw Pendulum Rod
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.65)';
        ctx.lineWidth = 5;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(cartX, trackY);
        ctx.lineTo(tipX, tipY);
        ctx.stroke();
        
        // Draw inner accent line on the rod (gives high-tech look)
        ctx.strokeStyle = 'var(--accent-pink)';
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(cartX, trackY);
        ctx.lineTo(tipX, tipY);
        ctx.stroke();

        // Draw Pendulum mass tip
        ctx.fillStyle = 'var(--accent-pink)';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.shadowBlur = 12;
        ctx.shadowColor = 'var(--accent-pink)';
        ctx.beginPath();
        ctx.arc(tipX, tipY, 16, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
        ctx.shadowBlur = 0; // Reset

        // Draw halo ring on mouse hover when dragging is ready
        if (this.isDragging) {
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.arc(tipX, tipY, 26, 0, 2 * Math.PI);
            ctx.stroke();
            ctx.setLineDash([]);
        }
    }

    drawArrow(fromx, fromy, tox, toy) {
        // Prevent drawing very small dots if force is negligible
        if (Math.abs(tox - fromx) < 4) return;

        const ctx = this.ctx;
        const headlen = 8; // length of head in pixels
        const dx = tox - fromx;
        const dy = toy - fromy;
        const angle = Math.atan2(dy, dx);
        
        ctx.beginPath();
        ctx.moveTo(fromx, fromy);
        ctx.lineTo(tox, toy);
        ctx.stroke();
        
        ctx.beginPath();
        ctx.moveTo(tox, toy);
        ctx.lineTo(tox - headlen * Math.cos(angle - Math.PI / 6), toy - headlen * Math.sin(angle - Math.PI / 6));
        ctx.lineTo(tox - headlen * Math.cos(angle + Math.PI / 6), toy - headlen * Math.sin(angle + Math.PI / 6));
        ctx.closePath();
        ctx.fill();
    }

    updateUIWidgets() {
        // Formats values shown in the overlay
        document.getElementById('overlay-x').innerText = `${this.state[0].toFixed(2)} m`;
        document.getElementById('overlay-xdot').innerText = `${this.state[1].toFixed(2)} m/s`;
        
        // Convert radians to degrees for readability
        let angleDeg = this.state[2] * (180.0 / Math.PI);
        let angVelDeg = this.state[3] * (180.0 / Math.PI);
        
        document.getElementById('overlay-theta').innerText = `${angleDeg.toFixed(1)}°`;
        document.getElementById('overlay-thetadot').innerText = `${angVelDeg.toFixed(1)}°/s`;

        document.getElementById('sim-time').innerText = `${this.time.toFixed(1)}s`;
    }

    loop() {
        requestAnimationFrame(() => this.loop());

        const now = performance.now();
        let elapsed = (now - this.lastTime) / 1000.0;
        this.lastTime = now;

        // Limit frame steps to prevent hanging during background tabs
        if (elapsed > 0.1) elapsed = 0.1;

        if (!this.isPaused) {
            this.accumulator += elapsed;
            
            // Step physics at fixed timestep
            let physicsRunCount = 0;
            while (this.accumulator >= this.dt) {
                this.physicsStep(this.dt);
                this.accumulator -= this.dt;
                
                // Safety limit for high execution bounds
                if (++physicsRunCount > 50) {
                    this.accumulator = 0;
                    break;
                }
            }

            // Feed real-time variables to charts (decimated to keep chart readable)
            if (physicsRunCount > 0) {
                this.chartPos.add(this.state[0]);
                
                // Keep angle in range [-180, 180] for chart readability
                let displayAngle = this.state[2] * (180.0 / Math.PI);
                displayAngle = ((displayAngle + 180) % 360) - 180;
                this.chartAngle.add(displayAngle);
                
                let activeForce = this.u_control + this.u_external + (this.isDragging ? this.dragForceX : 0.0);
                this.chartForce.add(activeForce);
            }
        }

        // Render Frame
        this.drawSimulation();
        this.updateUIWidgets();

        // Draw scrolling charts
        this.chartPos.draw();
        this.chartAngle.draw();
        this.chartForce.draw();
    }
}

// Instantiate simulator on window load
window.addEventListener('load', () => {
    window.labInstance = new LQRInvertedPendulum();
});
