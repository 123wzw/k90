import { SPHSimulator } from './sph-simulator.js';

class Main {
    constructor() {
        this.canvas = document.getElementById('webgpu-canvas');
        this.errorMessage = document.getElementById('error-message');
        this.simulator = null;
        this.isPaused = false;
        this.lastTime = 0;
        this.frameCount = 0;
        this.fpsUpdateTime = 0;
        
        this.params = {
            gravity: -980,
            viscosity: 3.0,
            restDensity: 1000,
            pressureCoeff: 200,
            particleRadius: 3.0,
            smoothingRadius: 20
        };
        
        this.init();
    }
    
    async init() {
        if (!navigator.gpu) {
            this.errorMessage.style.display = 'block';
            return;
        }
        
        try {
            this.simulator = new SPHSimulator(this.canvas, this.params);
            await this.simulator.init();
            this.setupGUI();
            this.updateStats();
            this.animate();
        } catch (error) {
            console.error('初始化失败:', error);
            this.errorMessage.style.display = 'block';
        }
    }
    
    setupGUI() {
        const gravitySlider = document.getElementById('gravity');
        const viscositySlider = document.getElementById('viscosity');
        const restDensitySlider = document.getElementById('rest-density');
        const pressureCoeffSlider = document.getElementById('pressure-coeff');
        const particleRadiusSlider = document.getElementById('particle-radius');
        const smoothingRadiusSlider = document.getElementById('smoothing-radius');
        
        gravitySlider.addEventListener('input', (e) => {
            this.params.gravity = parseFloat(e.target.value);
            document.getElementById('gravity-value').textContent = this.params.gravity;
            this.simulator.updateParams(this.params);
        });
        
        viscositySlider.addEventListener('input', (e) => {
            this.params.viscosity = parseFloat(e.target.value);
            document.getElementById('viscosity-value').textContent = this.params.viscosity.toFixed(1);
            this.simulator.updateParams(this.params);
        });
        
        restDensitySlider.addEventListener('input', (e) => {
            this.params.restDensity = parseFloat(e.target.value);
            document.getElementById('rest-density-value').textContent = this.params.restDensity;
            this.simulator.updateParams(this.params);
        });
        
        pressureCoeffSlider.addEventListener('input', (e) => {
            this.params.pressureCoeff = parseFloat(e.target.value);
            document.getElementById('pressure-coeff-value').textContent = this.params.pressureCoeff;
            this.simulator.updateParams(this.params);
        });
        
        particleRadiusSlider.addEventListener('input', (e) => {
            this.params.particleRadius = parseFloat(e.target.value);
            document.getElementById('particle-radius-value').textContent = this.params.particleRadius.toFixed(1);
            this.simulator.updateParams(this.params);
        });
        
        smoothingRadiusSlider.addEventListener('input', (e) => {
            this.params.smoothingRadius = parseFloat(e.target.value);
            document.getElementById('smoothing-radius-value').textContent = this.params.smoothingRadius;
            this.simulator.updateParams(this.params);
        });
        
        document.getElementById('reset-btn').addEventListener('click', () => {
            this.simulator.reset();
        });
        
        const pauseBtn = document.getElementById('pause-btn');
        pauseBtn.addEventListener('click', () => {
            this.isPaused = !this.isPaused;
            pauseBtn.textContent = this.isPaused ? '继续' : '暂停';
        });
        
        this.canvas.addEventListener('click', (e) => {
            const rect = this.canvas.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            this.simulator.addParticlesAtPosition(x, y, 50);
        });
    }
    
    updateStats() {
        document.getElementById('particle-count').textContent = this.simulator.particleCount;
        const gridSize = this.simulator.getGridSize();
        document.getElementById('grid-size').textContent = `${gridSize.x}x${gridSize.y}`;
    }
    
    animate(currentTime = 0) {
        requestAnimationFrame((t) => this.animate(t));
        
        const deltaTime = (currentTime - this.lastTime) / 1000;
        this.lastTime = currentTime;
        
        this.frameCount++;
        this.fpsUpdateTime += deltaTime;
        if (this.fpsUpdateTime >= 0.5) {
            const fps = Math.round(this.frameCount / this.fpsUpdateTime);
            document.getElementById('fps').textContent = fps;
            this.frameCount = 0;
            this.fpsUpdateTime = 0;
        }
        
        if (!this.isPaused) {
            this.simulator.step(deltaTime);
        }
        this.simulator.render();
        
        if (this.fpsUpdateTime >= 0.5) {
            this.updateStats();
        }
    }
}

window.addEventListener('DOMContentLoaded', () => {
    new Main();
});
