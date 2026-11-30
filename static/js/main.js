function copyBib(btn) {
  const pre = document.getElementById("bibtex");
  if (!pre) return;
  navigator.clipboard.writeText(pre.innerText).then(() => {
    const prior = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => {
      btn.textContent = prior;
    }, 1600);
  });
}

for (const player of document.querySelectorAll(".player")) {
  const video = player.querySelector("video");
  const caption = player.querySelector(".player-caption");
  const tabs = player.querySelectorAll(".player-tabs button");
  for (const tab of tabs) {
    tab.addEventListener("click", () => {
      for (const t of tabs) t.setAttribute("aria-pressed", String(t === tab));
      video.src = tab.dataset.src;
      if (caption) caption.textContent = tab.dataset.caption;
      video.play().catch(() => {});
    });
  }
}

const compareVideos = document.querySelectorAll("video[data-autoplay]");
if (compareVideos.length) {
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const video = entry.target;
        if (entry.isIntersecting) {
          video.play().catch(() => {});
        } else {
          video.pause();
        }
      }
    },
    { rootMargin: "120px" }
  );
  for (const video of compareVideos) observer.observe(video);
}