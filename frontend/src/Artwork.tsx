export function Logo() {
  return (
    <svg
      width="34"
      height="34"
      viewBox="0 0 36 36"
      fill="none"
      aria-hidden="true"
    >
      <path fill="#65e6b9" d="M2 8 10 4 19 21 28 4 35 8 19 35Z" />
      <path fill="#fff" d="M1 16 8 12 17 28 14 34Z" />
      <path fill="#299379" d="M15 14 20 5 25 8 19 20Z" />
    </svg>
  );
}
export function Waves() {
  return (
    <svg
      className="waves"
      viewBox="0 0 1200 330"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="fade">
          <stop stopColor="#68bda9" />
          <stop offset=".44" stopColor="#c6f2de" stopOpacity=".12" />
          <stop offset=".56" stopColor="#c6f2de" stopOpacity=".12" />
          <stop offset="1" stopColor="#68bda9" />
        </linearGradient>
      </defs>
      {Array.from({ length: 30 }, (_, i) => (
        <path
          key={i}
          fill="none"
          d={`M-10 ${88 + i * 6} C200 ${30 + i * 11},220 ${320 - i * 3},500 170 S820 ${340 - i * 4},940 ${190 + i * 2} S1110 ${30 + i * 5},1210 ${95 + i * 5}`}
          stroke="url(#fade)"
          strokeWidth=".85"
          opacity={0.26 - i * 0.005}
        />
      ))}
    </svg>
  );
}
export function Emblem() {
  return (
    <svg
      width="132"
      height="103"
      viewBox="0 0 160 126"
      aria-hidden="true"
      className="emblem"
    >
      <defs>
        <linearGradient id="emerald" x2=".8" y2="1">
          <stop stopColor="#56dfac" />
          <stop offset="1" stopColor="#007763" />
        </linearGradient>
        <linearGradient id="paper" x2=".5" y2="1">
          <stop stopColor="white" />
          <stop offset="1" stopColor="#cbf6e8" />
        </linearGradient>
        <filter id="shadow" x="-50%" y="-50%" width="200%" height="200%">
          <feDropShadow
            dx="0"
            dy="6"
            stdDeviation="6"
            floodColor="#006656"
            floodOpacity=".17"
          />
        </filter>
      </defs>
      <g filter="url(#shadow)">
        {[36, 20, 4].map((y, i) => (
          <g key={i} transform={`translate(0 ${y})`}>
            <path
              d="M22 34 L70 10 Q78 6 86 10 L135 34 Q144 39 135 44 L86 70 Q78 74 70 70 L22 44 Q13 39 22 34Z"
              fill={i === 2 ? "url(#paper)" : i === 1 ? "#94e2cc" : "#35b191"}
              stroke="#fff"
              strokeWidth="2"
            />
          </g>
        ))}
        <g stroke="#68bca7" fill="none" strokeWidth="3.5" strokeLinecap="round">
          <path d="M65 34L94 48M53 40L75 51M78 28L105 41" />
        </g>
        <path
          d="M112 53Q121 61 137 62V81Q137 100 112 112Q87 100 87 81V62Q102 61 112 53Z"
          fill="url(#emerald)"
          stroke="#fff"
          strokeWidth="3"
        />
        <path
          d="m101 80 8 8 15-16"
          fill="none"
          stroke="#fff"
          strokeWidth="5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </g>
      <path
        fill="#31b696"
        d="M25 11l3 8 8 3-8 3-3 8-3-8-8-3 8-3zM130 7l2 5 5 2-5 2-2 5-2-5-5-2 5-2z"
      />
    </svg>
  );
}
