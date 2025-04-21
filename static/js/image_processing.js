// image_processing.js - JavaScript for image processing and visualization

document.addEventListener('DOMContentLoaded', function() {
    // Check if we're on a page with an image
    const analysisImage = document.querySelector('img.img-fluid');
    if (analysisImage && window.location.pathname.includes('/upload_image')) {
        setupImageAnnotation(analysisImage);
    }
});

/**
 * Sets up image annotation overlay for detected species
 * @param {HTMLImageElement} imageElement - The image element to annotate
 */
function setupImageAnnotation(imageElement) {
    // Create a container for the image and overlay
    const container = document.createElement('div');
    container.className = 'position-relative';
    imageElement.parentNode.insertBefore(container, imageElement);
    container.appendChild(imageElement);
    
    // Create the annotation overlay
    const overlay = document.createElement('div');
    overlay.className = 'annotation-overlay position-absolute top-0 left-0 w-100 h-100';
    container.appendChild(overlay);
    
    // Get species information from the page
    const speciesName = document.querySelector('.card-body h4.h5').textContent.trim();
    const confidenceText = document.querySelector('.badge.bg-info').textContent.trim();
    const confidence = parseFloat(confidenceText.replace('Confidence: ', '').replace('%', '')) / 100;
    
    // Create annotation box - simulated detection area
    const annotationBox = document.createElement('div');
    
    // Position the box randomly within the image dimensions
    // In a real implementation, this would be based on actual object detection coordinates
    const boxWidth = Math.round(imageElement.offsetWidth * (0.4 + Math.random() * 0.4));
    const boxHeight = Math.round(imageElement.offsetHeight * (0.4 + Math.random() * 0.4));
    const boxLeft = Math.round(Math.random() * (imageElement.offsetWidth - boxWidth));
    const boxTop = Math.round(Math.random() * (imageElement.offsetHeight - boxHeight));
    
    annotationBox.className = 'annotation-box position-absolute';
    annotationBox.style.width = `${boxWidth}px`;
    annotationBox.style.height = `${boxHeight}px`;
    annotationBox.style.left = `${boxLeft}px`;
    annotationBox.style.top = `${boxTop}px`;
    annotationBox.style.border = '2px solid rgba(255, 165, 0, 0.8)';
    annotationBox.style.boxShadow = '0 0 10px rgba(255, 165, 0, 0.5)';
    annotationBox.style.borderRadius = '4px';
    
    // Create label
    const label = document.createElement('div');
    label.className = 'annotation-label position-absolute';
    label.style.top = '0';
    label.style.left = '0';
    label.style.transform = 'translateY(-100%)';
    label.style.backgroundColor = 'rgba(255, 165, 0, 0.8)';
    label.style.color = 'white';
    label.style.padding = '2px 6px';
    label.style.borderRadius = '4px 4px 0 0';
    label.style.fontSize = '12px';
    label.style.fontWeight = 'bold';
    label.textContent = `${speciesName} (${(confidence * 100).toFixed(1)}%)`;
    
    annotationBox.appendChild(label);
    overlay.appendChild(annotationBox);
    
    // Add event listeners for hover effects
    container.addEventListener('mouseenter', function() {
        annotationBox.style.backgroundColor = 'rgba(255, 165, 0, 0.2)';
    });
    
    container.addEventListener('mouseleave', function() {
        annotationBox.style.backgroundColor = 'transparent';
    });
}

/**
 * Extract image features for species identification (placeholder function)
 * @param {ImageData} imageData - Image data from canvas
 * @returns {Array} - Extracted features
 */
function extractImageFeatures(imageData) {
    // In a real implementation, this would perform feature extraction
    // such as color histograms, edge detection, etc.
    
    // Placeholder returns random features
    const features = [];
    for (let i = 0; i < 64; i++) {
        features.push(Math.random());
    }
    return features;
}

/**
 * Pre-process image for ML model input (placeholder function)
 * @param {HTMLImageElement} image - Image element to process
 * @returns {ImageData} - Processed image data
 */
function preprocessImage(image) {
    // Create canvas for image processing
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    
    // Set canvas size to standard model input size (224x224)
    canvas.width = 224;
    canvas.height = 224;
    
    // Draw and resize image to canvas
    ctx.drawImage(image, 0, 0, 224, 224);
    
    // Get image data
    const imageData = ctx.getImageData(0, 0, 224, 224);
    
    // In a real implementation, we would normalize pixel values here
    // imageData.data is a Uint8ClampedArray of pixel values [r,g,b,a,r,g,b,a,...]
    
    return imageData;
}
