function toggleInputMode() {
    const mode = document.getElementById("input-mode").value;
    const formFields = document.querySelectorAll("#fields-input input");
    const dictionaryInput = document.getElementById("dictionary-input");
    const fieldsInput = document.getElementById("fields-input");

    if (mode === "dictionary") {
        dictionaryInput.style.display = "block";
        fieldsInput.style.display = "none";

        // Remove 'required' from individual fields
        formFields.forEach(el => el.removeAttribute("required"));

    } else if (mode === "fields") {
        dictionaryInput.style.display = "none";
        fieldsInput.style.display = "block";

        // Add 'required' back to individual fields
        formFields.forEach(el => el.setAttribute("required", "true"));

    } else {
        dictionaryInput.style.display = "none";
        fieldsInput.style.display = "none";

        // Remove 'required' just in case
        formFields.forEach(el => el.removeAttribute("required"));
    }
}

document.addEventListener("DOMContentLoaded", function () {
    document.getElementById("predict-form").addEventListener("submit", function (e) {
        e.preventDefault(); 
        predict();
    });
});

async function predict() {
    const mode = document.getElementById("input-mode").value;
    let payload = {};

    if (mode === "dictionary") {
        const jsonInput = document.getElementById("json-input").value;
        try {
            payload = JSON.parse(jsonInput);
        } catch (e) {
            alert("Invalid JSON format. Please enter a valid JSON object.");
            return;
        }
    } else if (mode === "fields") {
        const form = document.getElementById("predict-form");
        const inputs = form.querySelectorAll("#fields-input input, #fields-input select");
        for (const input of inputs) {
            if (!input.value) {
                alert(`Please enter a value for ${input.name}`);
                return;
            }
            payload[input.name] = input.type === "number" ? parseFloat(input.value) : input.value;
        }
    } else {
        alert("Please select an input mode.");
        return;
    }

    try {
        const response = await fetch("http://localhost:8000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const errorText = await response.text();
            console.error("Backend error:", errorText);
            alert(`Prediction failed: ${errorText}`);
            return;
        }

        const result = await response.json();
        alert(`Prediction: ${result.response}`);
    } catch (error) {
        console.error("Prediction failed", error);
        alert("Prediction failed. Check console for details.");
    }
}