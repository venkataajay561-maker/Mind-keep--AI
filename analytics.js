/* =========================================================
   MindKeep AI - Student Learning Analytics Charts (Chart.js)
   ========================================================= */

document.addEventListener("DOMContentLoaded", function () {
    const dataElement = document.getElementById("analytics-data");
    if (!dataElement || typeof Chart === "undefined") {
        return;
    }

    let chartData = null;
    try {
        chartData = JSON.parse(dataElement.textContent);
    } catch (error) {
        console.error("Could not parse analytics chart data:", error);
        return;
    }

    if (!chartData) {
        return;
    }

    // Shared clean styling options for all charts
    Chart.defaults.font.family = '"Segoe UI", Arial, sans-serif';
    Chart.defaults.color = "#334155";

    // A. Learning Progress: Quiz Scores Over Time (Line Chart)
    const progressCanvas = document.getElementById("learningProgressChart");
    if (progressCanvas && chartData.learning_progress.labels.length > 0) {
        new Chart(progressCanvas, {
            type: "line",
            data: {
                labels: chartData.learning_progress.labels,
                datasets: [
                    {
                        label: "Quiz Score (%)",
                        data: chartData.learning_progress.scores,
                        borderColor: "#2563eb",
                        backgroundColor: "rgba(37, 99, 235, 0.14)",
                        borderWidth: 2.5,
                        pointBackgroundColor: "#1e40af",
                        pointRadius: 4,
                        tension: 0.25,
                        fill: true,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        min: 0,
                        max: 100,
                        ticks: {
                            callback: function (value) {
                                return value + "%";
                            },
                        },
                    },
                },
                plugins: {
                    legend: { display: false },
                },
            },
        });
    }

    // B. Knowledge Retention: Predicted Retention by Topic (Bar Chart)
    const retentionCanvas = document.getElementById("knowledgeRetentionChart");
    if (retentionCanvas && chartData.knowledge_retention.labels.length > 0) {
        const retentionColors = chartData.knowledge_retention.categories.map(function (cat) {
            if (cat === "Low") return "#dc2626";
            if (cat === "Medium") return "#d97706";
            return "#16a34a";
        });

        new Chart(retentionCanvas, {
            type: "bar",
            data: {
                labels: chartData.knowledge_retention.labels,
                datasets: [
                    {
                        label: "Predicted Retention (%)",
                        data: chartData.knowledge_retention.scores,
                        backgroundColor: retentionColors,
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        min: 0,
                        max: 100,
                        ticks: {
                            callback: function (value) {
                                return value + "%";
                            },
                        },
                    },
                },
                plugins: {
                    legend: { display: false },
                },
            },
        });
    }

    // C. Forgetting Risk: Low / Medium / High Counts (Doughnut Chart)
    const riskCanvas = document.getElementById("forgettingRiskChart");
    const riskTotal = chartData.forgetting_risk.reduce(function (a, b) {
        return a + b;
    }, 0);
    if (riskCanvas && riskTotal > 0) {
        new Chart(riskCanvas, {
            type: "doughnut",
            data: {
                labels: ["Low Risk (0–30%)", "Medium Risk (31–60%)", "High Risk (61–100%)"],
                datasets: [
                    {
                        data: chartData.forgetting_risk,
                        backgroundColor: ["#16a34a", "#d97706", "#dc2626"],
                        borderWidth: 2,
                        borderColor: "#ffffff",
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: "bottom",
                    },
                },
            },
        });
    }

    // D. Study Activity: Study Time Over Days (Bar Chart)
    const activityCanvas = document.getElementById("studyActivityChart");
    if (activityCanvas && chartData.study_activity.labels.length > 0) {
        new Chart(activityCanvas, {
            type: "bar",
            data: {
                labels: chartData.study_activity.labels,
                datasets: [
                    {
                        label: "Study Time (mins)",
                        data: chartData.study_activity.minutes,
                        backgroundColor: "#3b82f6",
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                    },
                },
                plugins: {
                    legend: { display: false },
                },
            },
        });
    }

    // E. Revision Progress: Completed vs Pending Revision Tasks (Doughnut Chart)
    const revisionCanvas = document.getElementById("revisionProgressChart");
    const revisionTotal = chartData.revision_progress.reduce(function (a, b) {
        return a + b;
    }, 0);
    if (revisionCanvas && revisionTotal > 0) {
        new Chart(revisionCanvas, {
            type: "doughnut",
            data: {
                labels: ["Completed Revisions", "Pending Revisions"],
                datasets: [
                    {
                        data: chartData.revision_progress,
                        backgroundColor: ["#16a34a", "#2563eb"],
                        borderWidth: 2,
                        borderColor: "#ffffff",
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: "bottom",
                    },
                },
            },
        });
    }
});
