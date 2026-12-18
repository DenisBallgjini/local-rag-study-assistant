document.addEventListener("DOMContentLoaded", () => {
  const overlay = document.getElementById("loading");
  const title = document.getElementById("loading-title");
  const copy = document.getElementById("loading-copy");
  const labels = {
    upload: ["Opening your PDF", "Extracting the lecture text."],
    answer: ["Searching your notes", "The first question also builds the document index."],
    summary: ["Generating your summary", "Processing lecture sections. This can take several minutes."],
    flashcards: ["Generating flashcards", "Preparing questions and answers from your lecture."],
    quiz: ["Generating your quiz", "Preparing practice questions from your lecture."]
  };
  document.querySelectorAll("form[data-task]").forEach(form => {
    form.addEventListener("submit", () => {
      const label = labels[form.dataset.task];
      if (!label || !overlay) return;
      title.textContent = label[0];
      copy.textContent = label[1];
      overlay.hidden = false;
      form.setAttribute("aria-busy", "true");
      form.querySelectorAll("button").forEach(button => button.disabled = true);
    });
  });
  window.addEventListener("pageshow", () => {
    if (overlay) overlay.hidden = true;
    document.querySelectorAll("form[data-task]").forEach(form => {
      form.removeAttribute("aria-busy");
      form.querySelectorAll("button").forEach(button => button.disabled = false);
    });
  });
  const result = document.getElementById("result") || document.querySelector(".error");
  if (result) result.scrollIntoView({block: "start"});
});

document.querySelectorAll("form[data-remove]").forEach(form => {
  form.addEventListener("submit", event => {
    if (!window.confirm("Remove " + form.dataset.remove + " and all saved work using this PDF? This cannot be undone.")) {
      event.preventDefault();
    }
  });
});
document.querySelectorAll(".scope").forEach(scope => {
  const options = [...scope.querySelectorAll("input[name=include]")];
  const refresh = () => {
    const full = options.filter(input => input.checked).length >= 3;
    options.forEach(input => { input.disabled = full && !input.checked; });
  };
  scope.addEventListener("change", refresh);
  window.addEventListener("pageshow", refresh);
  refresh();
});
