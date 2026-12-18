/* Marks the page for the iPhone-specific styles in theme.css:
     html.touch      a touch screen (no mouse hover)
     html.ios        an iPhone or iPad
     html.standalone opened from the Home Screen icon, full screen
     html.ios-browser in Safari, where the "Add to Home Screen" hint shows
   Dash loads every .js file in this folder on every page. */
(function () {
  var root = document.documentElement;
  var ua = navigator.userAgent;
  var ios = /iPhone|iPad|iPod/.test(ua) ||
            (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  var standalone = window.navigator.standalone === true ||
                   window.matchMedia('(display-mode: standalone)').matches;
  var dismissed = false;
  try { dismissed = localStorage.getItem('install-hint-dismissed') === '1'; } catch (e) {}

  if (window.matchMedia('(hover: none)').matches) root.classList.add('touch');
  if (ios) root.classList.add('ios');
  if (standalone) root.classList.add('standalone');
  if (ios && !standalone && !dismissed) root.classList.add('ios-browser');

  document.addEventListener('click', function (event) {
    if (event.target.closest && event.target.closest('.install-close')) {
      root.classList.remove('ios-browser');
      try { localStorage.setItem('install-hint-dismissed', '1'); } catch (e) {}
    }
  });
})();
