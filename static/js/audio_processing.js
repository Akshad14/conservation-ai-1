// audio_processing.js - JavaScript for audio visualization and processing

document.addEventListener('DOMContentLoaded', function() {
    // Check if we're on a page with audio player
    const audioElement = document.querySelector('audio');
    if (audioElement) {
        setupAudioVisualizer(audioElement);
    }
});

/**
 * Sets up an audio visualizer for the given audio element
 * @param {HTMLAudioElement} audioElement - The audio element to visualize
 */
function setupAudioVisualizer(audioElement) {
    // Create audio context and visualizer canvas
    const visualizerContainer = document.createElement('div');
    visualizerContainer.className = 'audio-visualizer mt-3';
    audioElement.parentNode.insertBefore(visualizerContainer, audioElement.nextSibling);
    
    const canvas = document.createElement('canvas');
    canvas.width = audioElement.offsetWidth;
    canvas.height = 100;
    canvas.className = 'w-100';
    visualizerContainer.appendChild(canvas);
    
    // Set up audio context and analyzer
    const audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const analyser = audioContext.createAnalyser();
    analyser.fftSize = 256;
    
    // Create media element source from audio element
    const source = audioContext.createMediaElementSource(audioElement);
    source.connect(analyser);
    analyser.connect(audioContext.destination);
    
    // Get canvas context for drawing
    const canvasContext = canvas.getContext('2d');
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);
    
    // Draw function for visualizer
    function draw() {
        requestAnimationFrame(draw);
        
        analyser.getByteFrequencyData(dataArray);
        
        canvasContext.fillStyle = 'rgba(18, 18, 18, 0.8)';
        canvasContext.fillRect(0, 0, canvas.width, canvas.height);
        
        const barWidth = (canvas.width / bufferLength) * 2.5;
        let barHeight;
        let x = 0;
        
        for(let i = 0; i < bufferLength; i++) {
            barHeight = dataArray[i] / 2;
            
            // Use a gradient color based on frequency
            const hue = i / bufferLength * 360;
            canvasContext.fillStyle = `hsl(${hue}, 100%, 50%)`;
            
            canvasContext.fillRect(x, canvas.height - barHeight, barWidth, barHeight);
            
            x += barWidth + 1;
        }
    }
    
    // Start visualization when audio plays
    audioElement.addEventListener('play', function() {
        if (audioContext.state === 'suspended') {
            audioContext.resume();
        }
        draw();
    });
    
    // Adjust canvas size on window resize
    window.addEventListener('resize', function() {
        canvas.width = audioElement.offsetWidth;
    });
}

/**
 * Detect if audio contains gunshot sounds (placeholder function)
 * @param {ArrayBuffer} audioData - Raw audio data
 * @returns {Object} - Detection results
 */
function detectGunshots(audioData) {
    // In a real implementation, this would analyze the audio data
    // using signal processing techniques to detect gunshot patterns
    
    // Placeholder implementation returns random result
    return {
        detected: Math.random() > 0.7,
        confidence: Math.random() * 0.5 + 0.5,
        timestamp: Math.random() * 10
    };
}

/**
 * Extract audio features for species identification (placeholder function)
 * @param {ArrayBuffer} audioData - Raw audio data
 * @returns {Array} - Extracted features
 */
function extractAudioFeatures(audioData) {
    // In a real implementation, this would perform feature extraction
    // such as MFCC, spectral centroids, etc.
    
    // Placeholder returns random features
    const features = [];
    for (let i = 0; i < 40; i++) {
        features.push(Math.random());
    }
    return features;
}
