/**
 * AI Interviewer - Dashboard Controller
 * Handles score ring animation, PDF report downloads, and interactive breakdown.
 */

document.addEventListener('DOMContentLoaded', () => {
    // Animate overall score ring
    const ring = document.getElementById('overall-ring-fill');
    if (ring) {
        // Initial reset
        const currentOffset = ring.style.strokeDashoffset;
        ring.style.strokeDashoffset = '314';
        setTimeout(() => {
            ring.style.strokeDashoffset = currentOffset;
        }, 100);
    }
});
