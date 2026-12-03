(async function () {
    const script = document.createElement('script');
    script.src = 'https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js';
    document.head.appendChild(script);

    script.onload = async () => {
        const { jsPDF } = window.jspdf;
        const pageContainers = document.querySelectorAll('.pdf-page');
        let pdf;

        console.log(`Starting sequential capture of ${pageContainers.length} pages...`);

        for (let i = 0; i < pageContainers.length; i++) {
            const container = pageContainers[i];
            container.scrollIntoView();

            // Wait for canvas to appear in this specific container
            let canvas = null;
            for (let attempt = 0; attempt < 20; attempt++) {
                canvas = container.querySelector('canvas');
                if (canvas) break;
                await new Promise(r => setTimeout(r, 200));
            }

            if (!canvas) {
                console.error(`Page ${i + 1} failed to load canvas.`);
                continue;
            }

            const imgData = canvas.toDataURL('image/jpeg', 1.0);

            if (i === 0) {
                pdf = new jsPDF({
                    orientation: canvas.width > canvas.height ? 'l' : 'p',
                    unit: 'px',
                    format: [canvas.width, canvas.height]
                });
            } else {
                pdf.addPage([canvas.width, canvas.height]);
            }

            pdf.addImage(imgData, 'JPEG', 0, 0, canvas.width, canvas.height);
            console.log(`Captured page ${i + 1}/${pageContainers.length}`);
        }

        pdf.save('downloaded_document.pdf');
        console.log("PDF reconstructed and downloaded successfully.");
    };
})();