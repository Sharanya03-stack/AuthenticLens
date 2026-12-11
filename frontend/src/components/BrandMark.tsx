import React from 'react';

interface BrandMarkProps {
  size?: number;
  monochrome?: boolean;
  className?: string;
}

/**
 * Minimal geometric AuthenticLens optical mark:
 * precision lens aperture + hairline reticle ticks + centered verification stroke.
 * Flat, monochrome-compatible, zero gradients.
 */
export const BrandMark: React.FC<BrandMarkProps> = ({
  size = 28,
  monochrome = false,
  className = '',
}) => {
  const outerStroke = monochrome ? 'currentColor' : '#F2F0E9';
  const tickStroke = monochrome ? 'currentColor' : '#777D78';
  const lensStroke = monochrome ? 'currentColor' : '#B8794B';

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <circle cx="16" cy="16" r="11.5" stroke={outerStroke} strokeWidth="1.6" />
      <line x1="16" y1="2.2" x2="16" y2="5.2" stroke={tickStroke} strokeWidth="1.4" strokeLinecap="round" />
      <line x1="16" y1="26.8" x2="16" y2="29.8" stroke={tickStroke} strokeWidth="1.4" strokeLinecap="round" />
      <line x1="2.2" y1="16" x2="5.2" y2="16" stroke={tickStroke} strokeWidth="1.4" strokeLinecap="round" />
      <line x1="26.8" y1="16" x2="29.8" y2="16" stroke={tickStroke} strokeWidth="1.4" strokeLinecap="round" />
      <circle cx="16" cy="16" r="6.4" stroke={lensStroke} strokeWidth="1.5" />
      <path
        d="M13.3 16.2L15.1 18L18.9 14.1"
        stroke={outerStroke}
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
};
