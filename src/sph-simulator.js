const PARTICLE_COUNT = 3000;
const WORKGROUP_SIZE = 64;
const MAX_PARTICLES_PER_CELL = 64;

export class SPHSimulator {
    constructor(canvas, params) {
        this.canvas = canvas;
        this.params = params;
        this.particleCount = PARTICLE_COUNT;
        this.device = null;
        this.context = null;
        this.presentationFormat = null;
        
        this.buffers = {};
        this.pipelines = {};
        this.bindGroups = {};
        this.textures = {};
        
        this.gridSize = { x: 0, y: 0 };
        this.gridCellCount = 0;
        
        this.particleData = null;
    }
    
    async init() {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            throw new Error('无法获取 GPU 适配器');
        }
        
        this.device = await adapter.requestDevice();
        this.context = this.canvas.getContext('webgpu');
        this.presentationFormat = navigator.gpu.getPreferredCanvasFormat();
        
        this.context.configure({
            device: this.device,
            format: this.presentationFormat,
            alphaMode: 'premultiplied'
        });
        
        this.calculateGridSize();
        this.initParticleData();
        this.createBuffers();
        this.createTextures();
        this.createPipelines();
        this.createBindGroups();
        this.uploadParticles();
    }
    
    calculateGridSize() {
        const cellSize = this.params.smoothingRadius;
        this.gridSize.x = Math.max(1, Math.ceil(this.canvas.clientWidth / cellSize));
        this.gridSize.y = Math.max(1, Math.ceil(this.canvas.clientHeight / cellSize));
        this.gridCellCount = this.gridSize.x * this.gridSize.y;
    }
    
    getGridSize() {
        return this.gridSize;
    }
    
    initParticleData() {
        this.particleData = new Float32Array(this.particleCount * 8);
        
        const cols = Math.ceil(Math.sqrt(this.particleCount * this.canvas.clientWidth / this.canvas.clientHeight));
        const rows = Math.ceil(this.particleCount / cols);
        const spacing = this.params.smoothingRadius * 0.55;
        
        let idx = 0;
        const startX = this.canvas.clientWidth * 0.2;
        const startY = this.canvas.clientHeight * 0.15;
        
        for (let i = 0; i < rows && idx < this.particleCount; i++) {
            for (let j = 0; j < cols && idx < this.particleCount; j++) {
                const offset = idx * 8;
                const x = startX + j * spacing + (Math.random() - 0.5) * 1.5;
                const y = startY + i * spacing + (Math.random() - 0.5) * 1.5;
                this.particleData[offset] = x;
                this.particleData[offset + 1] = y;
                this.particleData[offset + 2] = x;
                this.particleData[offset + 3] = y;
                this.particleData[offset + 4] = 0;
                this.particleData[offset + 5] = 0;
                this.particleData[offset + 6] = 0;
                this.particleData[offset + 7] = 0;
                idx++;
            }
        }
    }
    
    createBuffers() {
        const particleStride = 8 * 4;
        
        this.buffers.particles = this.device.createBuffer({
            size: this.particleCount * particleStride,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX
        });
        
        this.buffers.grid = this.device.createBuffer({
            size: this.gridCellCount * MAX_PARTICLES_PER_CELL * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        
        this.buffers.gridCounts = this.device.createBuffer({
            size: this.gridCellCount * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        
        this.buffers.uniforms = this.device.createBuffer({
            size: 256,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });
        
        this.buffers.renderUniforms = this.device.createBuffer({
            size: 256,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });
        
        const quadVertices = new Float32Array([
            -1, -1, 0, 0,
             1, -1, 1, 0,
             1,  1, 1, 1,
            -1, -1, 0, 0,
             1,  1, 1, 1,
            -1,  1, 0, 1
        ]);
        
        this.buffers.quad = this.device.createBuffer({
            size: quadVertices.byteLength,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST
        });
        this.device.queue.writeBuffer(this.buffers.quad, 0, quadVertices);
    }
    
    createTextures() {
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        
        this.textures.depth = this.device.createTexture({
            size: [width, height],
            format: 'r32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING
        });
        
        this.textures.thickness = this.device.createTexture({
            size: [width, height],
            format: 'r32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING
        });
        
        this.textures.blurredDepth = this.device.createTexture({
            size: [width, height],
            format: 'r32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING
        });
        
        this.textures.blurredThickness = this.device.createTexture({
            size: [width, height],
            format: 'r32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING
        });
        
        this.textures.depthView = this.textures.depth.createView();
        this.textures.thicknessView = this.textures.thickness.createView();
        this.textures.blurredDepthView = this.textures.blurredDepth.createView();
        this.textures.blurredThicknessView = this.textures.blurredThickness.createView();
        
        this.textures.depthSampler = this.device.createSampler({
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge'
        });
    }
    
    createPipelines() {
        const gridBuildModule = this.device.createShaderModule({
            code: this.getGridBuildShader()
        });
        
        const sphModule = this.device.createShaderModule({
            code: this.getSPHShader()
        });
        
        const particleRenderModule = this.device.createShaderModule({
            code: this.getParticleRenderShader()
        });
        
        const blurModule = this.device.createShaderModule({
            code: this.getBlurShader()
        });
        
        const pbrModule = this.device.createShaderModule({
            code: this.getPBRShader()
        });
        
        this.pipelines.gridBuild = this.device.createComputePipeline({
            layout: 'auto',
            compute: {
                module: gridBuildModule,
                entryPoint: 'main',
                constants: {
                    workgroupSize: WORKGROUP_SIZE
                }
            }
        });
        
        this.pipelines.sph = this.device.createComputePipeline({
            layout: 'auto',
            compute: {
                module: sphModule,
                entryPoint: 'main',
                constants: {
                    workgroupSize: WORKGROUP_SIZE
                }
            }
        });
        
        this.pipelines.particleRender = this.device.createRenderPipeline({
            layout: 'auto',
            vertex: {
                module: particleRenderModule,
                entryPoint: 'vertexMain',
                buffers: [{
                    arrayStride: 32,
                    stepMode: 'instance',
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x2' }
                    ]
                }]
            },
            fragment: {
                module: particleRenderModule,
                entryPoint: 'fragmentMain',
                targets: [
                    { format: 'r32float', blend: { color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' } } },
                    { format: 'r32float', blend: { color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' } } }
                ]
            },
            primitive: {
                topology: 'triangle-list'
            }
        });
        
        this.pipelines.blurH = this.device.createRenderPipeline({
            layout: 'auto',
            vertex: {
                module: blurModule,
                entryPoint: 'vertexMain',
                buffers: [{
                    arrayStride: 16,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x2' },
                        { shaderLocation: 1, offset: 8, format: 'float32x2' }
                    ]
                }]
            },
            fragment: {
                module: blurModule,
                entryPoint: 'fragmentMainH',
                targets: [
                    { format: 'r32float' },
                    { format: 'r32float' }
                ]
            },
            primitive: {
                topology: 'triangle-list'
            }
        });
        
        this.pipelines.blurV = this.device.createRenderPipeline({
            layout: 'auto',
            vertex: {
                module: blurModule,
                entryPoint: 'vertexMain',
                buffers: [{
                    arrayStride: 16,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x2' },
                        { shaderLocation: 1, offset: 8, format: 'float32x2' }
                    ]
                }]
            },
            fragment: {
                module: blurModule,
                entryPoint: 'fragmentMainV',
                targets: [
                    { format: 'r32float' },
                    { format: 'r32float' }
                ]
            },
            primitive: {
                topology: 'triangle-list'
            }
        });
        
        this.pipelines.pbr = this.device.createRenderPipeline({
            layout: 'auto',
            vertex: {
                module: pbrModule,
                entryPoint: 'vertexMain',
                buffers: [{
                    arrayStride: 16,
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x2' },
                        { shaderLocation: 1, offset: 8, format: 'float32x2' }
                    ]
                }]
            },
            fragment: {
                module: pbrModule,
                entryPoint: 'fragmentMain',
                targets: [{
                    format: this.presentationFormat,
                    blend: {
                        color: {
                            srcFactor: 'src-alpha',
                            dstFactor: 'one-minus-src-alpha',
                            operation: 'add'
                        },
                        alpha: {
                            srcFactor: 'src-alpha',
                            dstFactor: 'one-minus-src-alpha',
                            operation: 'add'
                        }
                    }
                }]
            },
            primitive: {
                topology: 'triangle-list'
            }
        });
    }
    
    createBindGroups() {
        this.bindGroups.gridBuild = this.device.createBindGroup({
            layout: this.pipelines.gridBuild.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.buffers.particles } },
                { binding: 1, resource: { buffer: this.buffers.grid } },
                { binding: 2, resource: { buffer: this.buffers.gridCounts } },
                { binding: 3, resource: { buffer: this.buffers.uniforms } }
            ]
        });
        
        this.bindGroups.sph = this.device.createBindGroup({
            layout: this.pipelines.sph.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.buffers.particles } },
                { binding: 1, resource: { buffer: this.buffers.grid } },
                { binding: 2, resource: { buffer: this.buffers.gridCounts } },
                { binding: 3, resource: { buffer: this.buffers.uniforms } }
            ]
        });
        
        this.bindGroups.particleRender = this.device.createBindGroup({
            layout: this.pipelines.particleRender.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.buffers.particles } },
                { binding: 1, resource: { buffer: this.buffers.renderUniforms } }
            ]
        });
        
        this.bindGroups.blurH = this.device.createBindGroup({
            layout: this.pipelines.blurH.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: this.textures.depthView },
                { binding: 1, resource: this.textures.thicknessView },
                { binding: 2, resource: this.textures.depthSampler },
                { binding: 3, resource: { buffer: this.buffers.renderUniforms } }
            ]
        });
        
        this.bindGroups.blurV = this.device.createBindGroup({
            layout: this.pipelines.blurV.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: this.textures.blurredDepthView },
                { binding: 1, resource: this.textures.blurredThicknessView },
                { binding: 2, resource: this.textures.depthSampler },
                { binding: 3, resource: { buffer: this.buffers.renderUniforms } }
            ]
        });
        
        this.bindGroups.pbr = this.device.createBindGroup({
            layout: this.pipelines.pbr.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: this.textures.blurredDepthView },
                { binding: 1, resource: this.textures.blurredThicknessView },
                { binding: 2, resource: this.textures.depthSampler },
                { binding: 3, resource: { buffer: this.buffers.renderUniforms } }
            ]
        });
    }
    
    uploadParticles() {
        this.device.queue.writeBuffer(this.buffers.particles, 0, this.particleData);
    }
    
    updateParams(params) {
        this.params = params;
        this.calculateGridSize();
    }
    
    updateUniforms(deltaTime) {
        const cflFactor = 0.4;
        const maxSpeed = 500.0;
        const dt = Math.min(deltaTime, cflFactor * this.params.smoothingRadius / maxSpeed);
        
        const uniforms = new Float32Array([
            this.canvas.clientWidth,
            this.canvas.clientHeight,
            this.gridSize.x,
            this.gridSize.y,
            this.params.smoothingRadius,
            this.params.particleRadius,
            this.params.restDensity,
            this.params.pressureCoeff,
            this.params.viscosity,
            this.params.gravity,
            dt,
            this.particleCount,
            MAX_PARTICLES_PER_CELL,
            maxSpeed,
            0, 0
        ]);
        
        this.device.queue.writeBuffer(this.buffers.uniforms, 0, uniforms);
        
        const time = performance.now() * 0.001;
        const renderUniforms = new Float32Array([
            this.canvas.clientWidth,
            this.canvas.clientHeight,
            1.0 / this.canvas.clientWidth,
            1.0 / this.canvas.clientHeight,
            0.05, 0.3, 0.9, 1.0,
            0.9, 0.95, 1.0, 1.0,
            this.canvas.clientWidth * 0.7, this.canvas.clientHeight * 0.3, 200.0, 1.0,
            1.0, 1.0, 1.0, 1.0,
            0.5, 0.3, 0.1, 0.0
        ]);
        
        this.device.queue.writeBuffer(this.buffers.renderUniforms, 0, renderUniforms);
    }
    
    resetGrid() {
        const zeros = new Uint32Array(this.gridCellCount).fill(0);
        this.device.queue.writeBuffer(this.buffers.gridCounts, 0, zeros);
    }
    
    step(deltaTime) {
        const dt = Math.min(deltaTime, 0.016);
        const substeps = Math.max(2, Math.ceil(dt / 0.003));
        const subDt = dt / substeps;
        
        for (let i = 0; i < substeps; i++) {
            this.updateUniforms(subDt);
            this.resetGrid();
            
            const commandEncoder = this.device.createCommandEncoder();
            
            let pass = commandEncoder.beginComputePass();
            pass.setPipeline(this.pipelines.gridBuild);
            pass.setBindGroup(0, this.bindGroups.gridBuild);
            pass.dispatchWorkgroups(Math.ceil(this.particleCount / WORKGROUP_SIZE));
            pass.end();
            
            pass = commandEncoder.beginComputePass();
            pass.setPipeline(this.pipelines.sph);
            pass.setBindGroup(0, this.bindGroups.sph);
            pass.dispatchWorkgroups(Math.ceil(this.particleCount / WORKGROUP_SIZE));
            pass.end();
            
            this.device.queue.submit([commandEncoder.finish()]);
        }
    }
    
    render() {
        this.updateUniforms(0.016);
        
        const commandEncoder = this.device.createCommandEncoder();
        
        const particlePass = commandEncoder.beginRenderPass({
            colorAttachments: [
                {
                    view: this.textures.depthView,
                    clearValue: { r: 1.0, g: 0, b: 0, a: 1 },
                    loadOp: 'clear',
                    storeOp: 'store'
                },
                {
                    view: this.textures.thicknessView,
                    clearValue: { r: 0, g: 0, b: 0, a: 1 },
                    loadOp: 'clear',
                    storeOp: 'store'
                }
            ]
        });
        
        particlePass.setPipeline(this.pipelines.particleRender);
        particlePass.setBindGroup(0, this.bindGroups.particleRender);
        particlePass.setVertexBuffer(0, this.buffers.particles);
        particlePass.draw(6, this.particleCount);
        particlePass.end();
        
        const blurHPass = commandEncoder.beginRenderPass({
            colorAttachments: [
                {
                    view: this.textures.blurredDepthView,
                    clearValue: { r: 1.0, g: 0, b: 0, a: 1 },
                    loadOp: 'clear',
                    storeOp: 'store'
                },
                {
                    view: this.textures.blurredThicknessView,
                    clearValue: { r: 0, g: 0, b: 0, a: 1 },
                    loadOp: 'clear',
                    storeOp: 'store'
                }
            ]
        });
        
        blurHPass.setPipeline(this.pipelines.blurH);
        blurHPass.setBindGroup(0, this.bindGroups.blurH);
        blurHPass.setVertexBuffer(0, this.buffers.quad);
        blurHPass.draw(6);
        blurHPass.end();
        
        const blurVPass = commandEncoder.beginRenderPass({
            colorAttachments: [
                {
                    view: this.textures.depthView,
                    clearValue: { r: 1.0, g: 0, b: 0, a: 1 },
                    loadOp: 'clear',
                    storeOp: 'store'
                },
                {
                    view: this.textures.thicknessView,
                    clearValue: { r: 0, g: 0, b: 0, a: 1 },
                    loadOp: 'clear',
                    storeOp: 'store'
                }
            ]
        });
        
        blurVPass.setPipeline(this.pipelines.blurV);
        blurVPass.setBindGroup(0, this.bindGroups.blurV);
        blurVPass.setVertexBuffer(0, this.buffers.quad);
        blurVPass.draw(6);
        blurVPass.end();
        
        const textureView = this.context.getCurrentTexture().createView();
        
        const pbrPass = commandEncoder.beginRenderPass({
            colorAttachments: [{
                view: textureView,
                clearValue: { r: 0.05, g: 0.05, b: 0.1, a: 1.0 },
                loadOp: 'clear',
                storeOp: 'store'
            }]
        });
        
        pbrPass.setPipeline(this.pipelines.pbr);
        pbrPass.setBindGroup(0, this.bindGroups.pbr);
        pbrPass.setVertexBuffer(0, this.buffers.quad);
        pbrPass.draw(6);
        pbrPass.end();
        
        this.device.queue.submit([commandEncoder.finish()]);
    }
    
    reset() {
        this.initParticleData();
        this.uploadParticles();
    }
    
    addParticlesAtPosition(x, y, count) {
    }
    
    handleResize() {
        this.calculateGridSize();
    }
    
    getGridBuildShader() {
        return `
struct Particle {
    pos: vec2f,
    prevPos: vec2f,
    vel: vec2f,
    density: f32,
    pressure: f32
};

struct Uniforms {
    canvasSize: vec2f,
    gridSize: vec2f,
    smoothingRadius: f32,
    particleRadius: f32,
    restDensity: f32,
    pressureCoeff: f32,
    viscosity: f32,
    gravity: f32,
    deltaTime: f32,
    particleCount: f32,
    maxParticlesPerCell: f32,
    maxSpeed: f32,
    padding: vec2f
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read_write> grid: array<u32>;
@group(0) @binding(2) var<storage, atomic> gridCounts: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> uniforms: Uniforms;

override workgroupSize: u32;

fn getGridCell(pos: vec2f) -> vec2i {
    let cellSize = uniforms.smoothingRadius;
    return vec2i(
        i32(clamp(pos.x / cellSize, 0.0, uniforms.gridSize.x - 1.0)),
        i32(clamp(pos.y / cellSize, 0.0, uniforms.gridSize.y - 1.0))
    );
}

fn getGridIndex(cell: vec2i) -> u32 {
    return u32(cell.y * i32(uniforms.gridSize.x) + cell.x);
}

@compute @workgroup_size(workgroupSize)
fn main(@builtin(global_invocation_id) global_id: vec3u) {
    let idx = global_id.x;
    if (idx >= u32(uniforms.particleCount)) {
        return;
    }
    
    let particle = particles[idx];
    let cell = getGridCell(particle.pos);
    let cellIdx = getGridIndex(cell);
    
    let count = atomicAdd(&gridCounts[cellIdx], 1u);
    if (count < u32(uniforms.maxParticlesPerCell)) {
        grid[cellIdx * u32(uniforms.maxParticlesPerCell) + count] = idx;
    }
}
`;
    }
    
    getSPHShader() {
        return `
struct Particle {
    pos: vec2f,
    prevPos: vec2f,
    vel: vec2f,
    density: f32,
    pressure: f32
};

struct Uniforms {
    canvasSize: vec2f,
    gridSize: vec2f,
    smoothingRadius: f32,
    particleRadius: f32,
    restDensity: f32,
    pressureCoeff: f32,
    viscosity: f32,
    gravity: f32,
    deltaTime: f32,
    particleCount: f32,
    maxParticlesPerCell: f32,
    maxSpeed: f32,
    padding: vec2f
};

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read> gridCounts: array<u32>;
@group(0) @binding(3) var<uniform> uniforms: Uniforms;

override workgroupSize: u32;

fn getGridCell(pos: vec2f) -> vec2i {
    let cellSize = uniforms.smoothingRadius;
    return vec2i(
        i32(clamp(pos.x / cellSize, 0.0, uniforms.gridSize.x - 1.0)),
        i32(clamp(pos.y / cellSize, 0.0, uniforms.gridSize.y - 1.0))
    );
}

fn getGridIndex(cell: vec2i) -> u32 {
    return u32(cell.y * i32(uniforms.gridSize.x) + cell.x);
}

fn poly6Kernel(r: f32, h: f32) -> f32 {
    if (r > h) { return 0.0; }
    let factor = 4.0 / (3.14159265 * pow(h, 8.0));
    let diff = h * h - r * r;
    return factor * diff * diff * diff;
}

fn spikyKernelGradient(r: f32, h: f32) -> f32 {
    if (r > h || r < 0.001) { return 0.0; }
    let factor = -30.0 / (3.14159265 * pow(h, 5.0));
    let diff = h - r;
    return factor * diff * diff;
}

fn viscosityKernelLaplacian(r: f32, h: f32) -> f32 {
    if (r > h) { return 0.0; }
    let factor = 40.0 / (3.14159265 * pow(h, 5.0));
    return factor * (h - r);
}

fn limitVelocity(vel: vec2f, maxSpeed: f32) -> vec2f {
    let speed = length(vel);
    if (speed > maxSpeed) {
        return vel * (maxSpeed / speed);
    }
    return vel;
}

@compute @workgroup_size(workgroupSize)
fn main(@builtin(global_invocation_id) global_id: vec3u) {
    let idx = global_id.x;
    if (idx >= u32(uniforms.particleCount)) {
        return;
    }
    
    let pi = particles[idx];
    let cell = getGridCell(pi.pos);
    let h = uniforms.smoothingRadius;
    let mass = 1.0;
    
    var density = 0.0;
    var velSum = vec2f(0.0);
    var densityWeight = 0.0;
    
    for (var dx: i32 = -1; dx <= 1; dx++) {
        for (var dy: i32 = -1; dy <= 1; dy++) {
            let neighborCell = cell + vec2i(dx, dy);
            if (neighborCell.x < 0 || neighborCell.x >= i32(uniforms.gridSize.x) ||
                neighborCell.y < 0 || neighborCell.y >= i32(uniforms.gridSize.y)) {
                continue;
            }
            
            let cellIdx = getGridIndex(neighborCell);
            let count = min(gridCounts[cellIdx], u32(uniforms.maxParticlesPerCell));
            
            for (var j: u32 = 0u; j < count; j++) {
                let jdx = grid[cellIdx * u32(uniforms.maxParticlesPerCell) + j];
                if (jdx >= u32(uniforms.particleCount)) { continue; }
                
                let pj = particles[jdx];
                let r = distance(pi.pos, pj.pos);
                let w = poly6Kernel(r, h);
                density += mass * w;
                
                if (jdx != idx && r > 0.001 && r < h) {
                    velSum += pj.vel * w;
                    densityWeight += w;
                }
            }
        }
    }
    
    density = max(density, 100.0);
    var pressure = uniforms.pressureCoeff * (density - uniforms.restDensity);
    pressure = max(pressure, 0.0);
    
    var pressureForce = vec2f(0.0);
    var viscosityForce = vec2f(0.0);
    
    for (var dx: i32 = -1; dx <= 1; dx++) {
        for (var dy: i32 = -1; dy <= 1; dy++) {
            let neighborCell = cell + vec2i(dx, dy);
            if (neighborCell.x < 0 || neighborCell.x >= i32(uniforms.gridSize.x) ||
                neighborCell.y < 0 || neighborCell.y >= i32(uniforms.gridSize.y)) {
                continue;
            }
            
            let cellIdx = getGridIndex(neighborCell);
            let count = min(gridCounts[cellIdx], u32(uniforms.maxParticlesPerCell));
            
            for (var j: u32 = 0u; j < count; j++) {
                let jdx = grid[cellIdx * u32(uniforms.maxParticlesPerCell) + j];
                if (jdx == idx || jdx >= u32(uniforms.particleCount)) { continue; }
                
                let pj = particles[jdx];
                let diff = pi.pos - pj.pos;
                let r = length(diff);
                
                if (r > h || r < 0.001) { continue; }
                
                let dir = normalize(diff);
                
                if (pj.density > 0.001) {
                    let avgPressure = (pressure + pj.pressure) / (2.0 * pj.density);
                    pressureForce += -mass * avgPressure * spikyKernelGradient(r, h) * dir;
                    
                    let viscosityTerm = viscosityKernelLaplacian(r, h) / pj.density;
                    viscosityForce += uniforms.viscosity * mass * (pj.vel - pi.vel) * viscosityTerm;
                }
            }
        }
    }
    
    let gravity = vec2f(0.0, uniforms.gravity);
    var acceleration = (pressureForce + viscosityForce) / density + gravity;
    
    acceleration = limitVelocity(acceleration, 10000.0);
    
    var newVel = pi.vel + uniforms.deltaTime * acceleration;
    
    if (densityWeight > 0.001) {
        let xsphFactor = 0.08;
        let avgVel = velSum / densityWeight;
        newVel = newVel * (1.0 - xsphFactor) + avgVel * xsphFactor;
    }
    
    newVel = limitVelocity(newVel, uniforms.maxSpeed);
    
    var newPos = pi.pos + uniforms.deltaTime * newVel;
    
    let radius = uniforms.particleRadius;
    let damping = 0.3;
    
    if (newPos.x < radius) {
        newPos.x = radius;
        newVel.x = -newVel.x * damping;
    }
    if (newPos.x > uniforms.canvasSize.x - radius) {
        newPos.x = uniforms.canvasSize.x - radius;
        newVel.x = -newVel.x * damping;
    }
    if (newPos.y < radius) {
        newPos.y = radius;
        newVel.y = -newVel.y * damping;
    }
    if (newPos.y > uniforms.canvasSize.y - radius) {
        newPos.y = uniforms.canvasSize.y - radius;
        newVel.y = -newVel.y * damping;
    }
    
    newVel *= 0.998;
    
    var pout = particles[idx];
    pout.prevPos = pi.pos;
    pout.pos = newPos;
    pout.vel = newVel;
    pout.density = density;
    pout.pressure = pressure;
    particles[idx] = pout;
}
`;
    }
    
    getParticleRenderShader() {
        return `
struct Particle {
    pos: vec2f,
    prevPos: vec2f,
    vel: vec2f,
    density: f32,
    pressure: f32
};

struct RenderUniforms {
    canvasSize: vec2f,
    invCanvasSize: vec2f,
    baseColor: vec4f,
    specularColor: vec4f,
    lightPos: vec4f,
    lightColor: vec4f,
    params: vec4f
};

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) center: vec2f
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
    var out: VertexOutput;
    
    let p = particles[instanceIndex];
    let particleRadius = 12.0;
    
    var quadPos = array<vec2f, 6>(
        vec2f(-1.0, -1.0),
        vec2f( 1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0,  1.0)
    );
    
    let localPos = quadPos[vertexIndex] * particleRadius;
    let worldPos = p.pos + localPos;
    
    let ndc = vec2f(
        (worldPos.x / uniforms.canvasSize.x) * 2.0 - 1.0,
        (1.0 - worldPos.y / uniforms.canvasSize.y) * 2.0 - 1.0
    );
    
    out.position = vec4f(ndc, 0.5, 1.0);
    out.uv = quadPos[vertexIndex] * 0.5 + 0.5;
    out.center = p.pos * uniforms.invCanvasSize;
    
    return out;
}

@fragment
fn fragmentMain(@location(0) uv: vec2f, @location(1) center: vec2f) -> @location(0) vec2f {
    let centerUV = vec2f(0.5, 0.5);
    let dist = length(uv - centerUV);
    
    if (dist > 0.5) {
        discard;
    }
    
    let smoothFactor = 1.0 - dist * 2.0;
    let smoothFactor2 = smoothFactor * smoothFactor;
    
    let depth = 0.5 - dist;
    let thickness = smoothFactor2;
    
    return vec2f(depth, thickness);
}
`;
    }
    
    getBlurShader() {
        return `
struct RenderUniforms {
    canvasSize: vec2f,
    invCanvasSize: vec2f,
    baseColor: vec4f,
    specularColor: vec4f,
    lightPos: vec4f,
    lightColor: vec4f,
    params: vec4f
};

@group(0) @binding(0) var depthTex: texture_2d<f32>;
@group(0) @binding(1) var thicknessTex: texture_2d<f32>;
@group(0) @binding(2) var depthSampler: sampler;
@group(0) @binding(3) var<uniform> uniforms: RenderUniforms;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f
};

@vertex
fn vertexMain(@location(0) pos: vec2f, @location(1) uv: vec2f) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4f(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fragmentMainH(@location(0) uv: vec2f) -> @location(0) vec2f {
    var depthSum = 0.0;
    var thicknessSum = 0.0;
    var weightSum = 0.0;
    
    let texelSize = uniforms.invCanvasSize;
    let blurRadius = 8;
    
    for (var i: i32 = -blurRadius; i <= blurRadius; i++) {
        let offset = f32(i) * texelSize.x;
        let sampleUV = uv + vec2f(offset, 0.0);
        let clampedUV = clamp(sampleUV, vec2f(0.0), vec2f(1.0));
        
        let depthSample = textureSample(depthTex, depthSampler, clampedUV).r;
        let thicknessSample = textureSample(thicknessTex, depthSampler, clampedUV).r;
        
        let weight = exp(-f32(i * i) / 16.0);
        
        depthSum += depthSample * weight;
        thicknessSum += thicknessSample * weight;
        weightSum += weight;
    }
    
    return vec2f(depthSum / weightSum, thicknessSum / weightSum);
}

@fragment
fn fragmentMainV(@location(0) uv: vec2f) -> @location(0) vec2f {
    var depthSum = 0.0;
    var thicknessSum = 0.0;
    var weightSum = 0.0;
    
    let texelSize = uniforms.invCanvasSize;
    let blurRadius = 8;
    
    for (var i: i32 = -blurRadius; i <= blurRadius; i++) {
        let offset = f32(i) * texelSize.y;
        let sampleUV = uv + vec2f(0.0, offset);
        let clampedUV = clamp(sampleUV, vec2f(0.0), vec2f(1.0));
        
        let depthSample = textureSample(depthTex, depthSampler, clampedUV).r;
        let thicknessSample = textureSample(thicknessTex, depthSampler, clampedUV).r;
        
        let weight = exp(-f32(i * i) / 16.0);
        
        depthSum += depthSample * weight;
        thicknessSum += thicknessSample * weight;
        weightSum += weight;
    }
    
    return vec2f(depthSum / weightSum, thicknessSum / weightSum);
}
`;
    }
    
    getPBRShader() {
        return `
struct RenderUniforms {
    canvasSize: vec2f,
    invCanvasSize: vec2f,
    baseColor: vec4f,
    specularColor: vec4f,
    lightPos: vec4f,
    lightColor: vec4f,
    params: vec4f
};

@group(0) @binding(0) var depthTex: texture_2d<f32>;
@group(0) @binding(1) var thicknessTex: texture_2d<f32>;
@group(0) @binding(2) var depthSampler: sampler;
@group(0) @binding(3) var<uniform> uniforms: RenderUniforms;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f
};

@vertex
fn vertexMain(@location(0) pos: vec2f, @location(1) uv: vec2f) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4f(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fragmentMain(@location(0) uv: vec2f) -> @location(0) vec4f {
    let thickness = textureSample(thicknessTex, depthSampler, uv).r;
    
    if (thickness < 0.05) {
        discard;
    }
    
    let depth = textureSample(depthTex, depthSampler, uv).r;
    
    let texelSize = uniforms.invCanvasSize;
    let dL = textureSample(depthTex, depthSampler, uv + vec2f(-texelSize.x, 0.0)).r;
    let dR = textureSample(depthTex, depthSampler, uv + vec2f(texelSize.x, 0.0)).r;
    let dU = textureSample(depthTex, depthSampler, uv + vec2f(0.0, -texelSize.y)).r;
    let dD = textureSample(depthTex, depthSampler, uv + vec2f(0.0, texelSize.y)).r;
    
    let normal = normalize(vec3(dL - dR, dU - dD, 0.1));
    
    let viewDir = vec3f(0.0, 0.0, 1.0);
    let lightPos = uniforms.lightPos.xyz;
    let fragPos = vec3f(uv * uniforms.canvasSize, depth * 100.0);
    let lightDir = normalize(lightPos - fragPos);
    
    let roughness = 0.2;
    let metallic = 0.1;
    let f0 = mix(vec3f(0.04), uniforms.baseColor.rgb, metallic);
    
    let halfDir = normalize(lightDir + viewDir);
    
    let ndf = pow(max(dot(normal, halfDir), 0.0), 64.0) / (3.14159 * roughness * roughness);
    
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(halfDir, viewDir), 0.0), 5.0);
    
    let geometry = 1.0 / (max(dot(normal, lightDir), 0.0) * max(dot(normal, viewDir), 0.0) + 0.001);
    
    let specular = ndf * fresnel * geometry / 4.0;
    let diffuse = uniforms.baseColor.rgb / 3.14159;
    
    let kS = fresnel;
    let kD = (1.0 - kS) * (1.0 - metallic);
    
    let radiance = uniforms.lightColor.rgb * 3.0;
    let nDotL = max(dot(normal, lightDir), 0.0);
    
    let lo = (kD * diffuse + specular) * radiance * nDotL;
    
    let ambient = 0.15 * uniforms.baseColor.rgb;
    let color = ambient + lo;
    
    let thicknessColor = mix(vec3f(0.0, 0.2, 0.5), uniforms.baseColor.rgb, clamp(thickness, 0.0, 1.0));
    let finalColor = mix(thicknessColor, color, 0.8);
    
    let hdrColor = finalColor / (finalColor + vec3f(1.0));
    let gammaCorrected = pow(hdrColor, vec3f(1.0 / 2.2));
    
    let alpha = clamp(thickness * 1.5, 0.0, 1.0);
    
    return vec4f(gammaCorrected, alpha);
}
`;
    }
}
