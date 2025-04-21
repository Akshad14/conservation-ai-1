// main.js - Main JavaScript file for Wildlife Conservation Tool

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Initialize popovers
    const popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
    popoverTriggerList.map(function (popoverTriggerEl) {
        return new bootstrap.Popover(popoverTriggerEl);
    });

    // File upload previews
    setupFileUploadPreviews();

    // Smooth scrolling for anchor links
    setupSmoothScrolling();
});

/**
 * Setup file upload preview functionality
 */
function setupFileUploadPreviews() {
    // Audio file preview
    const audioFileInput = document.getElementById('audio-file');
    if (audioFileInput) {
        audioFileInput.addEventListener('change', function(event) {
            const file = event.target.files[0];
            if (file) {
                const fileInfo = document.createElement('div');
                fileInfo.className = 'alert alert-info mt-2';
                fileInfo.innerHTML = `
                    <i class="fas fa-file-audio me-2"></i>
                    <strong>${file.name}</strong> selected (${formatFileSize(file.size)})
                `;
                
                // Clear previous info
                const previousInfo = audioFileInput.parentElement.querySelector('.alert');
                if (previousInfo) {
                    previousInfo.remove();
                }
                
                // Add new info
                audioFileInput.parentElement.appendChild(fileInfo);
            }
        });
    }

    // Image file preview
    const imageFileInput = document.getElementById('image-file');
    if (imageFileInput) {
        imageFileInput.addEventListener('change', function(event) {
            const file = event.target.files[0];
            if (file) {
                const reader = new FileReader();
                
                reader.onload = function(e) {
                    const fileInfo = document.createElement('div');
                    fileInfo.className = 'alert alert-info mt-2';
                    fileInfo.innerHTML = `
                        <div class="d-flex align-items-center">
                            <div class="me-3">
                                <i class="fas fa-file-image fs-2"></i>
                            </div>
                            <div>
                                <strong>${file.name}</strong> selected (${formatFileSize(file.size)})
                            </div>
                        </div>
                    `;
                    
                    // Clear previous info
                    const previousInfo = imageFileInput.parentElement.querySelector('.alert');
                    if (previousInfo) {
                        previousInfo.remove();
                    }
                    
                    // Add new info
                    imageFileInput.parentElement.appendChild(fileInfo);
                };
                
                reader.readAsDataURL(file);
            }
        });
    }
}

/**
 * Format file size in human-readable format
 * @param {number} bytes - File size in bytes
 * @returns {string} - Formatted file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * Setup smooth scrolling for anchor links
 */
function setupSmoothScrolling() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            
            const targetId = this.getAttribute('href');
            if (targetId === '#') return;
            
            const targetElement = document.querySelector(targetId);
            if (targetElement) {
                targetElement.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

/**
 * Show a loading spinner
 * @param {HTMLElement} button - The button element to show loading state on
 * @param {string} loadingText - Optional text to show during loading
 */
function showLoading(button, loadingText = 'Processing...') {
    const originalContent = button.innerHTML;
    button.disabled = true;
    button.innerHTML = `
        <span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span>
        ${loadingText}
    `;
    button.setAttribute('data-original-content', originalContent);
}

/**
 * Hide loading spinner and restore button
 * @param {HTMLElement} button - The button element to restore
 */
function hideLoading(button) {
    const originalContent = button.getAttribute('data-original-content');
    if (originalContent) {
        button.innerHTML = originalContent;
    }
    button.disabled = false;
}
