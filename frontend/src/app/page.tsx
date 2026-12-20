"use client";

import Image from "next/image";
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:7860";

const MAX_IMAGES = 4;
const MAX_FILE_MB = 10;
const MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024;
const IMAGE_LABELS = ["Front", "Side", "Back", "Detail"];

const focusRing =
  "outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/70 focus-visible:ring-offset-2 focus-visible:ring-offset-slate-900";

type StyleKey =
  | "auto"
  | "luxury"
  | "premium_studio"
  | "minimalist"
  | "ecommerce"
  | "bold_promo"
  | "seasonal"
  | "social"
  | "lifestyle";
type PlatformKey =
  | "instagram_square"
  | "instagram_portrait"
  | "instagram_story"
  | "facebook_feed"
  | "ecommerce"
  | "custom";
type LanguageKey = "en" | "ur" | "bilingual";
type ProductPosition = "auto" | "center" | "top" | "bottom" | "left" | "right";
type JobStatus = "processing" | "done" | "error";

type PickedImage = {
  id: string;
  file: File;
  url: string;
  label: string;
};

type ExportFormat = {
  format: string;
  label: string;
  url: string;
  width: number;
  height: number;
  mime_type: string;
};

type ValidationCheck = {
  id: string;
  label: string;
  status: "pass" | "warn" | "fail";
  detail: string;
};

type ValidationReport = {
  passed: boolean;
  score: number;
  checks: ValidationCheck[];
  warnings: string[];
  errors: string[];
};

type JobIdentity = {
  authoritative_brand?: string | null;
  brand_source?: string | null;
  display_name?: string | null;
  brand_conflict_detected?: boolean;
  conflict_terms?: string[];
  visible_text?: unknown;
};

type JobResponse = {
  status: JobStatus;
  original_url?: string | null;
  cutout_url?: string | null;
  ad_url?: string | null;
  ad_jpeg_url?: string | null;
  high_res_url?: string | null;
  high_res_jpeg_url?: string | null;
  lifestyle_url?: string | null;
  exports?: ExportFormat[] | null;
  headline?: string | null;
  supporting_text?: string | null;
  professional_description?: string | null;
  caption?: string | null;
  key_selling_points?: string[] | null;
  hashtags?: string[] | null;
  seo_keywords?: string[] | null;
  cta?: string | null;
  badge?: string | null;
  discount_badge?: string | null;
  original_price?: number | null;
  discounted_price?: number | null;
  currency?: string | null;
  template?: string | null;
  template_label?: string | null;
  mode?: string | null;
  width?: number | null;
  height?: number | null;
  validation?: ValidationReport | null;
  identity?: JobIdentity | null;
  warnings?: string[] | null;
  ai_warnings?: string[] | null;
  error?: string | null;
};

type VariationQuantity = 1 | 3 | 5;

type VariationItem = {
  variation_index: number;
  variation_id?: string | null;
  style?: string | null;
  template?: string | null;
  template_label?: string | null;
  style_label?: string | null;
  concept?: string | null;
  explanation?: string | null;
  visual_mood?: string | null;
  color_palette?: string[] | null;
  composition?: string | null;
  typography?: string | null;
  product_preservation?: string | null;
  headline?: string | null;
  supporting_text?: string | null;
  cta?: string | null;
  badge?: string | null;
  discount_badge?: string | null;
  caption?: string | null;
  status: string;
  error?: string | null;
  quality_score?: number | null;
  width?: number | null;
  height?: number | null;
  mode?: string | null;
  ad_url?: string | null;
  ad_jpeg_url?: string | null;
  high_res_url?: string | null;
  high_res_jpeg_url?: string | null;
  exports?: ExportFormat[] | null;
  validation?: ValidationReport | null;
  selected?: boolean;
  warnings?: string[] | null;
};

type VariationJob = {
  variation_id: string;
  status: string;
  variation_count: number;
  platform?: string | null;
  language?: string | null;
  width?: number | null;
  height?: number | null;
  original_url?: string | null;
  cutout_url?: string | null;
  identity?: JobIdentity | null;
  selected_variation_index?: number | null;
  variations?: VariationItem[] | null;
  warnings?: string[] | null;
  error?: string | null;
  created_at?: number | null;
};

type CreativeAnalysis = {
  analysis?: {
    product_type?: string | null;
    visible_brand?: string | null;
    brand_confidence?: number | null;
    visible_text?: unknown;
    key_features?: string[] | null;
    materials?: string[] | null;
    colors?: string[] | null;
    physical_details?: string | null;
    target_audience?: string | null;
    suggested_keywords?: string[] | null;
    visual_notes?: string | null;
    suggested_lifestyle_scene?: string | null;
  } | null;
  identity?: (JobIdentity & { forbidden_brands?: string[] | null }) | null;
  creative_brief?: {
    product_analysis?: {
      product_type?: string | null;
      brand?: string | null;
      brand_confidence?: number | null;
      main_colors?: string[] | null;
      materials?: string[] | null;
      key_features?: string[] | null;
      visible_text?: string[] | null;
      target_audience_guess?: string | null;
    } | null;
    advertising_strategy?: {
      recommended_style?: string | null;
      target_audience?: string | null;
      advertising_objective?: string | null;
      visual_mood?: string | null;
      color_palette?: string[] | null;
      background_concept?: string | null;
      lighting_direction?: string | null;
      composition_direction?: string | null;
      typography_direction?: string | null;
      recommended_headline?: string | null;
      supporting_copy?: string | null;
      cta_recommendation?: string | null;
      recommended_formats?: string[] | null;
      creative_variations?: string | string[] | null;
      product_preservation_requirements?: string | null;
    } | null;
    creative_brief?: unknown;
    confidence_score?: number | null;
    uncertainties?: string[] | null;
  } | null;
  recommended_style?: string | null;
  suggested_styles?: string[] | null;
  confidence_score?: number | null;
  uncertainties?: string[] | null;
  warnings?: string[] | null;
};

type SavedDraft = {
  version: 1;
  productName?: string;
  rawDescription?: string;
  brandName?: string;
  accentColor?: string;
  productScale?: number;
  productPosition?: string;
  highRes?: boolean;
  customWidth?: string;
  customHeight?: string;
  currency?: string;
  originalPrice?: string;
  discountedPrice?: string;
  isInteractive?: boolean;
  variationQuantity?: number;
  style?: string;
  platform?: string;
  language?: string;
  headline?: string;
  caption?: string;
  professionalDescription?: string;
  jobId?: string | null;
  result?: JobResponse | null;
};

const DRAFT_KEY = "adbloom.draft.v1";
const CURRENCIES = ["PKR", "USD", "AED"];

const STYLES: { key: StyleKey; label: string; hint: string; dot: string }[] = [
  {
    key: "auto",
    label: "Auto",
    hint: "Smart default — picks the most fitting template for your product.",
    dot: "bg-gradient-to-br from-violet-400 via-pink-400 to-amber-300",
  },
  {
    key: "luxury",
    label: "Luxury",
    hint: "Dark editorial stage, gold accents and a subtle product reflection.",
    dot: "bg-amber-300",
  },
  {
    key: "premium_studio",
    label: "Studio",
    hint: "Warm studio backdrop, pedestal and magazine-style typography.",
    dot: "bg-stone-300",
  },
  {
    key: "minimalist",
    label: "Minimal",
    hint: "Clean whitespace, restrained type and a gallery-like frame.",
    dot: "bg-zinc-200",
  },
  {
    key: "ecommerce",
    label: "E-com",
    hint: "Clear product stage with an info card, selling points and CTA.",
    dot: "bg-blue-400",
  },
  {
    key: "bold_promo",
    label: "Promo",
    hint: "High-contrast offer layout with oversized discount and price energy.",
    dot: "bg-red-400",
  },
  {
    key: "seasonal",
    label: "Seasonal",
    hint: "Rich celebratory emerald and gold palette with framed elegance.",
    dot: "bg-emerald-400",
  },
  {
    key: "social",
    label: "Social",
    hint: "Vibrant gradient, playful shapes and thumb-stopping modern type.",
    dot: "bg-fuchsia-400",
  },
  {
    key: "lifestyle",
    label: "Lifestyle",
    hint: "Natural editorial scene with warm sunlight and grounded depth.",
    dot: "bg-sky-300",
  },
];

const PLATFORMS: { key: PlatformKey; label: string }[] = [
  { key: "instagram_square", label: "Instagram Square · 1080×1080" },
  { key: "instagram_portrait", label: "Instagram Portrait · 1080×1350" },
  { key: "instagram_story", label: "Story / Reel · 1080×1920" },
  { key: "facebook_feed", label: "Facebook Feed · 1200×1500" },
  { key: "ecommerce", label: "E-commerce Product · 1080×1080" },
  { key: "custom", label: "Custom Size" },
];

const POSITIONS: { key: ProductPosition; label: string }[] = [
  { key: "auto", label: "Auto" },
  { key: "center", label: "Center" },
  { key: "top", label: "Top" },
  { key: "bottom", label: "Bottom" },
  { key: "left", label: "Left" },
  { key: "right", label: "Right" },
];

const TEMPLATE_LABELS: Record<string, string> = {
  luxury: "Luxury",
  premium_studio: "Premium Studio",
  minimalist: "Minimalist",
  ecommerce: "Modern E-commerce",
  bold_promo: "Bold Promotional",
  seasonal: "Seasonal Campaign",
  social: "Social Media",
  lifestyle: "Premium Lifestyle",
};

const LEGACY_PLATFORM_MAP: Record<string, PlatformKey> = {
  instagram_post: "instagram_square",
  facebook_ad: "facebook_feed",
  daraz_listing: "ecommerce",
};

const LEGACY_STYLE_MAP: Record<string, StyleKey> = {
  festive: "seasonal",
  minimal: "minimalist",
  sale: "bold_promo",
  outdoor: "lifestyle",
};

const LANGUAGES: { key: LanguageKey; label: string }[] = [
  { key: "en", label: "English" },
  { key: "ur", label: "Urdu" },
  { key: "bilingual", label: "Urdu + English Bilingual" },
];

const VARIATION_OPTIONS: { value: VariationQuantity; label: string; hint: string }[] = [
  { value: 1, label: "Single", hint: "One polished ad, fastest turnaround." },
  { value: 3, label: "3 Variations", hint: "Three distinct art directions to compare." },
  { value: 5, label: "5 Variations", hint: "A full spread of five distinct styles." },
];

const VARIATION_STYLE_OPTIONS = STYLES.filter((item) => item.key !== "auto");

const PROGRESS_STEPS = [
  "Uploading your product photos…",
  "Refining the background removal and product edges…",
  "Reading visible brand, shape, material and color…",
  "Writing grounded copy and checking brand identity…",
  "Composing the professional ad and validating exports…",
];

const inputClass =
  "w-full rounded-xl border border-slate-700/80 bg-slate-950/60 px-3.5 py-2.5 text-sm text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-emerald-400/70 focus:ring-2 focus:ring-emerald-400/15";
const compactInputClass =
  "w-full rounded-lg border border-slate-700/80 bg-slate-950/60 px-2 py-1.5 text-[11px] text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-emerald-400/70 focus:ring-2 focus:ring-emerald-400/15";
const labelClass = "mb-1.5 block text-[11px] font-semibold uppercase tracking-[.14em] text-slate-400";
const panelClass = "rounded-2xl border border-slate-800/80 bg-slate-900/55 backdrop-blur";
const subPanelClass = "rounded-xl border border-slate-800 bg-slate-950/50 p-4";

function IconSpark({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3Z" strokeLinejoin="round" />
      <path d="M19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z" strokeLinejoin="round" />
    </svg>
  );
}

function IconUpload({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M12 16V4m0 0L8 8m4-4 4 4" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" strokeLinecap="round" />
    </svg>
  );
}

function IconPlus({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" className={className} aria-hidden="true">
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

function IconTrash({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M4 7h16M9 7V5h6v2m3 0-1 13H7L6 7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function IconDownload({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M12 4v12m0 0 4-4m-4 4-4-4" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M5 19h14" strokeLinecap="round" />
    </svg>
  );
}

function IconShare({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12Z" strokeLinejoin="round" />
    </svg>
  );
}

function IconCopy({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M15 9V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h3" />
    </svg>
  );
}

function IconCheck({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="m5 12 4 4 10-10" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function IconRefresh({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M20 11a8 8 0 1 0-2.3 6.3" strokeLinecap="round" />
      <path d="M20 4v7h-7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function IconExternal({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
      <path d="M14 4h6v6M20 4l-8 8" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4" strokeLinecap="round" />
    </svg>
  );
}

function absoluteUrl(url?: string | null) {
  if (!url) return "";
  if (/^https?:\/\//i.test(url)) return url;
  return `${API_URL}${url.startsWith("/") ? url : `/${url}`}`;
}

function paletteColor(value: string) {
  const trimmed = (value || "").trim();
  if (/^#?[0-9a-fA-F]{6}$/.test(trimmed)) {
    return trimmed.startsWith("#") ? trimmed : `#${trimmed}`;
  }
  const lower = trimmed.toLowerCase();
  const known: [string, string][] = [
    ["rose gold", "#b76e79"],
    ["gold", "#d4af37"],
    ["black", "#111827"],
    ["white", "#f8fafc"],
    ["silver", "#c0c0c0"],
    ["grey", "#9ca3af"],
    ["gray", "#9ca3af"],
    ["blue", "#60a5fa"],
    ["green", "#34d399"],
    ["red", "#f87171"],
    ["pink", "#f472b6"],
    ["brown", "#a16207"],
    ["beige", "#e7d8c9"],
    ["purple", "#a78bfa"],
    ["orange", "#fb923c"],
    ["yellow", "#facc15"],
  ];
  for (const [needle, color] of known) {
    if (lower.includes(needle)) return color;
  }
  return "#64748b";
}

export default function Home() {
  const [productImages, setProductImages] = useState<PickedImage[]>([]);
  const [referenceImages, setReferenceImages] = useState<PickedImage[]>([]);
  const [draggingProduct, setDraggingProduct] = useState(false);
  const [draggingReference, setDraggingReference] = useState(false);
  const [productName, setProductName] = useState("");
  const [rawDescription, setRawDescription] = useState("");
  const [brandName, setBrandName] = useState("");
  const [accentColor, setAccentColor] = useState("");
  const [productScale, setProductScale] = useState(1);
  const [productPosition, setProductPosition] = useState<ProductPosition>("auto");
  const [highRes, setHighRes] = useState(false);
  const [customWidth, setCustomWidth] = useState("1080");
  const [customHeight, setCustomHeight] = useState("1350");
  const [logoFile, setLogoFile] = useState<{ file: File; url: string } | null>(null);
  const [currency, setCurrency] = useState("PKR");
  const [originalPrice, setOriginalPrice] = useState("");
  const [discountedPrice, setDiscountedPrice] = useState("");
  const [isInteractive, setIsInteractive] = useState(false);
  const [style, setStyle] = useState<StyleKey>("auto");
  const [platform, setPlatform] = useState<PlatformKey>("instagram_square");
  const [language, setLanguage] = useState<LanguageKey>("en");
  const [variationQuantity, setVariationQuantity] = useState<VariationQuantity>(3);
  const [creativeAnalysis, setCreativeAnalysis] = useState<CreativeAnalysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [creativeError, setCreativeError] = useState<string | null>(null);
  const [variationJob, setVariationJob] = useState<VariationJob | null>(null);
  const [variationError, setVariationError] = useState<string | null>(null);
  const [regeneratingIndex, setRegeneratingIndex] = useState<number | null>(null);
  const [variationView, setVariationView] = useState<"gallery" | "compare">("gallery");
  const [editingVariation, setEditingVariation] = useState<number | null>(null);
  const [variationDraft, setVariationDraft] = useState<{
    style: string;
    headline: string;
    supporting_text: string;
    cta: string;
    badge: string;
  }>({ style: "premium_studio", headline: "", supporting_text: "", cta: "", badge: "" });
  const [busy, setBusy] = useState(false);
  const [stepIndex, setStepIndex] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResult] = useState<JobResponse | null>(null);
  const [aiWarningDismissed, setAiWarningDismissed] = useState(false);
  const [headline, setHeadline] = useState("");
  const [caption, setCaption] = useState("");
  const [professionalDescription, setProfessionalDescription] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [compareValue, setCompareValue] = useState(50);
  const [isDownloading, setIsDownloading] = useState(false);
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<{ images?: string; productName?: string }>({});
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [navStep, setNavStep] = useState(0);
  const [draftReady, setDraftReady] = useState(false);
  const [draftRestored, setDraftRestored] = useState(false);
  const [draftSaved, setDraftSaved] = useState(false);
  const [mobileTyping, setMobileTyping] = useState(false);

  const productInputRef = useRef<HTMLInputElement>(null);
  const referenceInputRef = useRef<HTMLInputElement>(null);
  const logoInputRef = useRef<HTMLInputElement>(null);
  const replaceInputRef = useRef<HTMLInputElement>(null);
  const replaceIdRef = useRef<string | null>(null);
  const productUploadButtonRef = useRef<HTMLButtonElement>(null);
  const productNameRef = useRef<HTMLInputElement>(null);
  const productSectionRef = useRef<HTMLDivElement>(null);
  const detailsSectionRef = useRef<HTMLDivElement>(null);
  const pricingSectionRef = useRef<HTMLDivElement>(null);
  const resultSectionRef = useRef<HTMLElement>(null);
  const controlsScrollRef = useRef<HTMLDivElement>(null);
  const urlsRef = useRef<Set<string>>(new Set());
  const runTokenRef = useRef(0);
  const analyzeTokenRef = useRef(0);
  const variationTokenRef = useRef(0);
  const productDragDepth = useRef(0);
  const referenceDragDepth = useRef(0);
  const skipDraftSaveRef = useRef(true);

  useEffect(() => {
    const urls = urlsRef.current;
    return () => {
      runTokenRef.current += 1;
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, []);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(DRAFT_KEY);
      if (raw) {
        const draft = JSON.parse(raw) as SavedDraft;
        if (draft.version !== 1) throw new Error("Unsupported draft version");
        if (typeof draft.productName === "string") setProductName(draft.productName);
        if (typeof draft.rawDescription === "string") setRawDescription(draft.rawDescription);
        if (typeof draft.brandName === "string") setBrandName(draft.brandName);
        if (typeof draft.accentColor === "string" && /^#[0-9a-fA-F]{6}$/.test(draft.accentColor)) {
          setAccentColor(draft.accentColor);
        }
        if (typeof draft.productScale === "number" && draft.productScale >= 0.7 && draft.productScale <= 1.15) {
          setProductScale(draft.productScale);
        }
        if (POSITIONS.some((item) => item.key === draft.productPosition)) {
          setProductPosition(draft.productPosition as ProductPosition);
        }
        if (typeof draft.highRes === "boolean") setHighRes(draft.highRes);
        if (typeof draft.customWidth === "string") setCustomWidth(draft.customWidth);
        if (typeof draft.customHeight === "string") setCustomHeight(draft.customHeight);
        if (typeof draft.originalPrice === "string") setOriginalPrice(draft.originalPrice);
        if (typeof draft.discountedPrice === "string") setDiscountedPrice(draft.discountedPrice);
        if (typeof draft.isInteractive === "boolean") setIsInteractive(draft.isInteractive);
        if (typeof draft.currency === "string" && CURRENCIES.includes(draft.currency)) setCurrency(draft.currency);
        const restoredStyle = draft.style ? LEGACY_STYLE_MAP[draft.style] ?? draft.style : "auto";
        if (STYLES.some((item) => item.key === restoredStyle)) setStyle(restoredStyle as StyleKey);
        const restoredPlatform = draft.platform ? LEGACY_PLATFORM_MAP[draft.platform] ?? draft.platform : "instagram_square";
        if (PLATFORMS.some((item) => item.key === restoredPlatform)) setPlatform(restoredPlatform as PlatformKey);
        if (LANGUAGES.some((item) => item.key === draft.language)) setLanguage(draft.language as LanguageKey);
        if (draft.variationQuantity === 1 || draft.variationQuantity === 3 || draft.variationQuantity === 5) {
          setVariationQuantity(draft.variationQuantity);
        }
        if (typeof draft.jobId === "string") setJobId(draft.jobId);

        const savedResult =
          draft.result &&
          typeof draft.result === "object" &&
          typeof draft.result.ad_url === "string" &&
          draft.result.ad_url.length > 0
            ? draft.result
            : null;
        if (savedResult) {
          setResult(savedResult);
          setHeadline(typeof draft.headline === "string" ? draft.headline : savedResult.headline ?? "");
          setCaption(typeof draft.caption === "string" ? draft.caption : savedResult.caption ?? "");
          setProfessionalDescription(
            typeof draft.professionalDescription === "string"
              ? draft.professionalDescription
              : savedResult.professional_description ?? "",
          );
        } else {
          if (typeof draft.headline === "string") setHeadline(draft.headline);
          if (typeof draft.caption === "string") setCaption(draft.caption);
          if (typeof draft.professionalDescription === "string") setProfessionalDescription(draft.professionalDescription);
        }

        setDraftRestored(true);
        window.setTimeout(() => setDraftRestored(false), 3200);
      }
    } catch {
      // Ignore unreadable or outdated drafts.
    } finally {
      setDraftReady(true);
    }
  }, []);

  useEffect(() => {
    if (!draftReady) return;
    if (skipDraftSaveRef.current) {
      skipDraftSaveRef.current = false;
      return;
    }
    const timer = window.setTimeout(() => {
      try {
        const draft: SavedDraft = {
          version: 1,
          productName,
          rawDescription,
          brandName,
          accentColor,
          productScale,
          productPosition,
          highRes,
          customWidth,
          customHeight,
          currency,
          originalPrice,
          discountedPrice,
          isInteractive,
          variationQuantity,
          style,
          platform,
          language,
          headline,
          caption,
          professionalDescription,
          jobId,
          result,
        };
        window.localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
        setDraftSaved(true);
      } catch {
        // Storage may be unavailable or full — keep the app usable.
      }
    }, 450);
    return () => window.clearTimeout(timer);
  }, [
    draftReady,
    productName,
    rawDescription,
    brandName,
    accentColor,
    productScale,
    productPosition,
    highRes,
    customWidth,
    customHeight,
    currency,
    originalPrice,
    discountedPrice,
    isInteractive,
    variationQuantity,
    style,
    platform,
    language,
    headline,
    caption,
    professionalDescription,
    jobId,
    result,
  ]);

  useEffect(() => {
    const isTextEntry = (target: EventTarget | null) => {
      if (!(target instanceof HTMLElement)) return false;
      if (target.isContentEditable) return true;
      if (target.tagName === "TEXTAREA") return true;
      if (target.tagName === "INPUT") {
        const type = (target as HTMLInputElement).type;
        return !["checkbox", "radio", "file", "range", "button", "submit", "reset", "color", "hidden"].includes(type);
      }
      return false;
    };
    const isMobile = () => window.matchMedia("(max-width: 1023px)").matches;
    const handleFocusIn = (event: FocusEvent) => {
      if (isMobile() && isTextEntry(event.target)) setMobileTyping(true);
    };
    const handleFocusOut = () => {
      window.setTimeout(() => setMobileTyping(isMobile() && isTextEntry(document.activeElement)), 0);
    };
    document.addEventListener("focusin", handleFocusIn);
    document.addEventListener("focusout", handleFocusOut);
    return () => {
      document.removeEventListener("focusin", handleFocusIn);
      document.removeEventListener("focusout", handleFocusOut);
    };
  }, []);

  useEffect(() => {
    if (!("IntersectionObserver" in window)) return;
    const desktop = window.matchMedia("(min-width: 1024px)").matches;
    const root = desktop ? controlsScrollRef.current : null;
    const targets =
      desktop && root
        ? [productSectionRef.current, detailsSectionRef.current, pricingSectionRef.current]
        : [productSectionRef.current, detailsSectionRef.current, pricingSectionRef.current, resultSectionRef.current];
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const index = targets.indexOf(entry.target as (typeof targets)[number]);
          if (index >= 0) setNavStep(index);
        });
      },
      { root, rootMargin: "-10% 0px -70% 0px", threshold: 0 },
    );
    targets.forEach((target) => {
      if (target) observer.observe(target);
    });
    return () => observer.disconnect();
  }, []);

  const registerUrl = useCallback((url: string) => {
    urlsRef.current.add(url);
  }, []);

  const releaseUrl = useCallback((url: string) => {
    URL.revokeObjectURL(url);
    urlsRef.current.delete(url);
  }, []);

  const pickFiles = useCallback(
    (files: File[], currentCount: number, prefix: string): { picked: PickedImage[]; notices: string[] } => {
      const picked: PickedImage[] = [];
      const notices = new Set<string>();
      const remaining = Math.max(0, MAX_IMAGES - currentCount);

      for (const file of files) {
        if (!file.type.startsWith("image/")) {
          notices.add("Only image files are supported.");
          continue;
        }
        if (file.size > MAX_FILE_BYTES) {
          notices.add(`Each image must be ${MAX_FILE_MB}MB or smaller.`);
          continue;
        }
        if (picked.length >= remaining) {
          notices.add(`Up to ${MAX_IMAGES} images can be added.`);
          continue;
        }
        const url = URL.createObjectURL(file);
        registerUrl(url);
        const position = currentCount + picked.length;
        picked.push({
          id: `${prefix}-${Date.now()}-${picked.length}-${Math.random().toString(16).slice(2)}`,
          file,
          url,
          label: IMAGE_LABELS[position] ?? `Angle ${position + 1}`,
        });
      }

      return { picked, notices: Array.from(notices) };
    },
    [registerUrl],
  );

  const addProductFiles = useCallback(
    (files: File[]) => {
      if (!files.length) return;
      const { picked, notices } = pickFiles(files, productImages.length, "product");
      if (picked.length) {
        setProductImages((previous) => [...previous, ...picked]);
        setFieldErrors((previous) => ({ ...previous, images: undefined }));
      }
      setUploadNotice(notices.length ? notices.join(" ") : null);
      setError(null);
    },
    [pickFiles, productImages.length],
  );

  const addReferenceFiles = useCallback(
    (files: File[]) => {
      if (!files.length) return;
      const { picked, notices } = pickFiles(files, referenceImages.length, "reference");
      if (picked.length) {
        setReferenceImages((previous) => [...previous, ...picked]);
      }
      setUploadNotice(notices.length ? notices.join(" ") : null);
      setError(null);
    },
    [pickFiles, referenceImages.length],
  );

  const setLogo = (file: File | null) => {
    if (!file) return;
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setUploadNotice("Brand logo must be a PNG, JPG or WEBP image (transparent PNG recommended).");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setUploadNotice(`Brand logo must be ${MAX_FILE_MB}MB or smaller.`);
      return;
    }
    if (logoFile) releaseUrl(logoFile.url);
    const url = URL.createObjectURL(file);
    registerUrl(url);
    setLogoFile({ file, url });
    setUploadNotice(null);
  };

  const removeLogo = () => {
    if (logoFile) releaseUrl(logoFile.url);
    setLogoFile(null);
    if (logoInputRef.current) logoInputRef.current.value = "";
  };

  const replaceProductImage = (files: FileList | null) => {
    const file = files?.[0];
    const targetId = replaceIdRef.current;
    replaceIdRef.current = null;
    if (!file || !targetId) return;
    if (!file.type.startsWith("image/")) {
      setUploadNotice("Only image files are supported.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setUploadNotice(`Each image must be ${MAX_FILE_MB}MB or smaller.`);
      return;
    }
    const url = URL.createObjectURL(file);
    registerUrl(url);
    setProductImages((previous) =>
      previous.map((item) => {
        if (item.id !== targetId) return item;
        releaseUrl(item.url);
        return { ...item, file, url };
      }),
    );
    setUploadNotice(null);
    setFieldErrors((previous) => ({ ...previous, images: undefined }));
  };

  const removeProductImage = (id: string) => {
    setProductImages((previous) => {
      const target = previous.find((item) => item.id === id);
      if (target) releaseUrl(target.url);
      return previous
        .filter((item) => item.id !== id)
        .map((item, index) => ({
          ...item,
          label: IMAGE_LABELS[index] ?? `Angle ${index + 1}`,
        }));
    });
  };

  const removeReferenceImage = (id: string) => {
    setReferenceImages((previous) => {
      const target = previous.find((item) => item.id === id);
      if (target) releaseUrl(target.url);
      return previous.filter((item) => item.id !== id);
    });
  };

  const discountPercent = useMemo(() => {
    const original = Number(originalPrice);
    const discounted = Number(discountedPrice);
    if (!Number.isFinite(original) || !Number.isFinite(discounted) || original <= 0 || discounted < 0 || discounted >= original) {
      return null;
    }
    return Math.round(((original - discounted) / original) * 100);
  }, [originalPrice, discountedPrice]);

  const priceLabel = useMemo(() => {
    const discounted = Number(discountedPrice);
    if (!Number.isFinite(discounted)) return currency;
    return `${currency} ${discounted.toLocaleString()}`;
  }, [currency, discountedPrice]);

  const priceErrors = useMemo(() => {
    const errors: { original?: string; discounted?: string; compare?: string } = {};
    const originalText = originalPrice.trim();
    const discountedText = discountedPrice.trim();
    const original = originalText === "" ? null : Number(originalText);
    const discounted = discountedText === "" ? null : Number(discountedText);

    if (original !== null && (!Number.isFinite(original) || original < 0)) {
      errors.original = "Enter a valid amount that is zero or greater.";
    }
    if (discounted !== null && (!Number.isFinite(discounted) || discounted < 0)) {
      errors.discounted = "Enter a valid amount that is zero or greater.";
    }
    if (
      !errors.original &&
      !errors.discounted &&
      original !== null &&
      discounted !== null &&
      discounted >= original &&
      (original > 0 || discounted > 0)
    ) {
      errors.compare = "Discounted price should be lower than the original price.";
    }
    return errors;
  }, [originalPrice, discountedPrice]);

  const priceErrorText = priceErrors.original || priceErrors.discounted || priceErrors.compare || null;

  const beforeUrl = productImages[0]?.url ?? null;
  const afterUrl = result?.ad_url ? absoluteUrl(result.ad_url) : null;
  const previewStale = Boolean(error && result && !busy);
  const displayHeadline = headline;
  const displayCaption = caption;
  const displayDescription = professionalDescription;
  const displayHashtags = result?.hashtags ?? [];
  const displayKeywords = result?.seo_keywords ?? [];

  const creativeStrategy = creativeAnalysis?.creative_brief?.advertising_strategy;
  const creativeProduct = creativeAnalysis?.creative_brief?.product_analysis;
  const creativeRecommended = creativeAnalysis?.recommended_style || creativeStrategy?.recommended_style;
  const creativePalette = creativeStrategy?.color_palette ?? creativeProduct?.main_colors ?? [];
  const creativeFeatures = creativeProduct?.key_features ?? [];
  const creativeSuggested = creativeAnalysis?.suggested_styles ?? [];
  const variationDoneCount = (variationJob?.variations ?? []).filter((item) => item.status === "done").length;
  const variationTotalCount = variationJob?.variation_count || variationQuantity;
  const selectedVariationIndex =
    variationJob?.selected_variation_index ??
    (variationJob?.variations ?? []).find((item) => item.selected)?.variation_index ??
    null;
  const applySuggestedStyle = (key: string) => {
    if (STYLES.some((item) => item.key === key)) setStyle(key as StyleKey);
  };
  const generateLabel = variationQuantity > 1 ? `Generate ${variationQuantity} Variations` : "Generate Ad";

  const hasCopyEdits =
    Boolean(result) &&
    (headline !== (result?.headline ?? "") ||
      caption !== (result?.caption ?? "") ||
      professionalDescription !== (result?.professional_description ?? ""));

  const hasImages = productImages.length > 0;
  const hasName = productName.trim().length > 0;
  const steps = [
    { label: "Photos", done: hasImages },
    { label: "Details", done: hasName },
    { label: "Offer & style", done: hasImages && hasName },
    { label: "Generate", done: Boolean(result) && !busy },
  ];
  const readiness = busy
    ? "Generating your ad…"
    : !hasImages
      ? "Next: add a product photo"
      : !hasName
        ? "Next: enter a product name"
        : "Ready to generate";

  const comparisonStyle = useMemo<CSSProperties>(() => {
    if (result?.width && result?.height) {
      return {
        width: "100%",
        maxWidth: result.height > result.width ? 440 : 560,
        aspectRatio: `${result.width} / ${result.height}`,
      };
    }
    if (platform === "instagram_story") {
      return { height: "min(62vh, 560px)", aspectRatio: "9 / 16" };
    }
    if (platform === "instagram_portrait" || platform === "facebook_feed") {
      return { width: "100%", maxWidth: 460, aspectRatio: "4 / 5" };
    }
    if (platform === "custom") {
      const widthValue = Number(customWidth) || 1080;
      const heightValue = Number(customHeight) || 1080;
      return {
        width: "100%",
        maxWidth: heightValue > widthValue ? 440 : 560,
        aspectRatio: `${widthValue} / ${heightValue}`,
      };
    }
    return { width: "100%", maxWidth: 560, aspectRatio: "1 / 1" };
  }, [platform, result?.width, result?.height, customWidth, customHeight]);

  const copyToClipboard = async (key: string, value: string) => {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = value;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey((current) => (current === key ? null : current)), 1600);
  };

  const scrollToResult = () => {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    resultSectionRef.current?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  };

  const scrollToField = (target: HTMLElement | null, focusTarget?: HTMLElement | null) => {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.requestAnimationFrame(() => {
      target?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
      focusTarget?.focus({ preventScroll: true });
    });
  };

  const scrollToStep = (index: number) => {
    setNavStep(index);
    const targets = [
      productSectionRef.current,
      detailsSectionRef.current,
      pricingSectionRef.current,
      resultSectionRef.current,
    ];
    const target = targets[index];
    if (!target) return;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    target.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  };

  const resetCopyEdits = () => {
    if (!result) return;
    setHeadline(result.headline ?? "");
    setCaption(result.caption ?? "");
    setProfessionalDescription(result.professional_description ?? "");
  };

  const syncResultFromVariation = (job: VariationJob, preferredIndex?: number) => {
    const variations = job.variations ?? [];
    let index = preferredIndex;
    if (index == null) index = job.selected_variation_index ?? undefined;
    if (index == null) index = variations.find((item) => item.selected)?.variation_index;
    if (index == null) index = variations.find((item) => item.status === "done")?.variation_index;
    if (index == null) return;
    const item = variations.find((entry) => entry.variation_index === index) ?? variations[index];
    if (!item || item.status !== "done" || !item.ad_url) return;

    const conflictWarnings = job.identity?.brand_conflict_detected
      ? [
          `Conflicting brand input was resolved to visible product brand '${
            job.identity.authoritative_brand || job.identity.display_name || "the visible product"
          }'.`,
        ]
      : [];
    const warnings = Array.from(
      new Set([...(job.warnings ?? []), ...conflictWarnings, ...(item.warnings ?? [])]),
    );

    setResult({
      status: "done",
      original_url: job.original_url,
      cutout_url: job.cutout_url,
      ad_url: item.ad_url,
      ad_jpeg_url: item.ad_jpeg_url,
      high_res_url: item.high_res_url,
      high_res_jpeg_url: item.high_res_jpeg_url,
      exports: item.exports,
      headline: item.headline,
      supporting_text: item.supporting_text,
      caption: item.caption,
      cta: item.cta,
      badge: item.badge,
      discount_badge: item.discount_badge,
      template: item.style,
      template_label:
        item.style_label || TEMPLATE_LABELS[item.style ?? ""] || item.template_label || "Custom template",
      mode: item.mode,
      width: item.width,
      height: item.height,
      validation: item.validation,
      identity: job.identity ?? null,
      warnings,
      ai_warnings: [],
      error: null,
    });
    setHeadline(item.headline ?? "");
    setCaption(item.caption ?? "");
    setProfessionalDescription("");
    setCompareValue(50);
    setAiWarningDismissed(false);
  };

  const handleAnalyzeCreative = async () => {
    const nextErrors: { images?: string; productName?: string } = {};
    if (!productImages.length) nextErrors.images = "Add at least one product photo before analyzing.";
    if (!productName.trim()) nextErrors.productName = "Enter a product name before analyzing.";
    if (nextErrors.images || nextErrors.productName) {
      setFieldErrors(nextErrors);
      setCreativeError(nextErrors.images || nextErrors.productName || null);
      if (nextErrors.images) {
        scrollToField(productSectionRef.current, productUploadButtonRef.current);
      } else {
        scrollToField(productNameRef.current, productNameRef.current);
      }
      return;
    }
    setFieldErrors({});
    setCreativeError(null);
    const token = ++analyzeTokenRef.current;
    setAnalyzing(true);
    try {
      const formData = new FormData();
      productImages.forEach((item, index) => {
        formData.append("product_images", item.file, item.file.name);
        if (index === 0) formData.append("file", item.file, item.file.name);
      });
      formData.append("product_name", productName.trim());
      formData.append("raw_description", rawDescription.trim());
      formData.append("brand_name", brandName.trim());
      formData.append("style", style);
      formData.append("template", style);
      formData.append("platform", platform);
      formData.append("language", language);
      const response = await fetch(`${API_URL}/api/creative/analyze`, { method: "POST", body: formData });
      const payload = (await response.json().catch(() => ({}))) as CreativeAnalysis & { detail?: string };
      if (analyzeTokenRef.current !== token) return;
      if (!response.ok) {
        throw new Error(payload.detail || `Creative analysis failed (${response.status})`);
      }
      setCreativeAnalysis(payload);
    } catch (analyzeError) {
      if (analyzeTokenRef.current === token) {
        setCreativeError(
          analyzeError instanceof Error ? analyzeError.message : "Creative analysis failed. Please try again.",
        );
      }
    } finally {
      if (analyzeTokenRef.current === token) setAnalyzing(false);
    }
  };

  const handleSelectVariation = async (index: number) => {
    if (!variationJob || regeneratingIndex !== null) return;
    const item = (variationJob.variations ?? [])[index];
    if (!item || item.status !== "done") return;
    setVariationError(null);
    try {
      const response = await fetch(`${API_URL}/api/variations/${variationJob.variation_id}/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ variation_index: index }),
      });
      const payload = (await response.json().catch(() => ({}))) as VariationJob & { detail?: string };
      if (!response.ok) {
        throw new Error(payload.detail || `Selection failed (${response.status})`);
      }
      setVariationJob(payload);
      syncResultFromVariation(payload, index);
    } catch (selectError) {
      setVariationError(selectError instanceof Error ? selectError.message : "Could not select that variation.");
    }
  };

  const beginEditVariation = (item: VariationItem) => {
    setEditingVariation(item.variation_index);
    setVariationDraft({
      style: item.style || "premium_studio",
      headline: item.headline ?? "",
      supporting_text: item.supporting_text ?? "",
      cta: item.cta ?? "",
      badge: item.badge ?? "",
    });
    setVariationError(null);
  };

  const regenerateVariation = async (
    index: number,
    payload: { style: string; headline: string; supporting_text: string; cta: string; badge: string },
  ) => {
    if (!variationJob || regeneratingIndex !== null) return;
    const token = ++variationTokenRef.current;
    const variationId = variationJob.variation_id;
    setRegeneratingIndex(index);
    setVariationError(null);
    setVariationJob((previous) =>
      previous
        ? {
            ...previous,
            status: "processing",
            variations: (previous.variations ?? []).map((item, itemIndex) =>
              itemIndex === index ? { ...item, status: "rendering", error: null } : item,
            ),
          }
        : previous,
    );
    try {
      const startResponse = await fetch(`${API_URL}/api/variations/${variationId}/regenerate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          variation_index: index,
          style: payload.style,
          headline: payload.headline,
          supporting_text: payload.supporting_text,
          cta: payload.cta,
          badge: payload.badge,
        }),
      });
      const startPayload = (await startResponse.json().catch(() => ({}))) as { detail?: string };
      if (variationTokenRef.current !== token) return;
      if (!startResponse.ok) {
        throw new Error(startPayload.detail || `Regeneration failed (${startResponse.status})`);
      }
      const startedAt = Date.now();
      for (;;) {
        await new Promise((resolve) => window.setTimeout(resolve, 1500));
        if (variationTokenRef.current !== token) return;
        if (Date.now() - startedAt > 180000) throw new Error("Variation regeneration timed out. Please try again.");
        const jobResponse = await fetch(`${API_URL}/api/variations/${variationId}`, { cache: "no-store" });
        const job = (await jobResponse.json().catch(() => ({}))) as VariationJob & { detail?: string };
        if (variationTokenRef.current !== token) return;
        if (!jobResponse.ok) throw new Error(job.detail || `Variation lookup failed (${jobResponse.status})`);
        const target = (job.variations ?? [])[index];
        if (target && target.status === "rendering") {
          setVariationJob(job);
          continue;
        }
        setVariationJob(job);
        if (!target || target.status !== "done") {
          throw new Error(target?.error || job.error || "Variation regeneration failed.");
        }
        const selectedIndex =
          job.selected_variation_index ??
          (job.variations ?? []).find((item) => item.selected)?.variation_index ??
          null;
        if (selectedIndex == null || selectedIndex === index) {
          syncResultFromVariation(job, index);
        }
        setEditingVariation(null);
        break;
      }
    } catch (regenError) {
      if (variationTokenRef.current === token) {
        setVariationError(
          regenError instanceof Error ? regenError.message : "Variation regeneration failed. Please try again.",
        );
        try {
          const refreshResponse = await fetch(`${API_URL}/api/variations/${variationId}`, { cache: "no-store" });
          if (refreshResponse.ok) setVariationJob((await refreshResponse.json()) as VariationJob);
        } catch {
          // Keep the last known job state.
        }
      }
    } finally {
      if (variationTokenRef.current === token) setRegeneratingIndex(null);
    }
  };

  const cancelGeneration = () => {
    runTokenRef.current += 1;
    variationTokenRef.current += 1;
    setBusy(false);
    setJobId(null);
    setStepIndex(0);
    setError(null);
    setStatusNotice("Stopped waiting for this preview. Your settings are unchanged.");
  };

  const resetForm = () => {
    setProductImages([]);
    setReferenceImages([]);
    setProductName("");
    setRawDescription("");
    setBrandName("");
    setAccentColor("");
    setProductScale(1);
    setProductPosition("auto");
    setHighRes(false);
    setCustomWidth("1080");
    setCustomHeight("1350");
    setCurrency("PKR");
    setOriginalPrice("");
    setDiscountedPrice("");
    setIsInteractive(false);
    setStyle("auto");
    setPlatform("instagram_square");
    setLanguage("en");
    setVariationQuantity(3);
    setCreativeAnalysis(null);
    setCreativeError(null);
    setAnalyzing(false);
    setVariationJob(null);
    setVariationError(null);
    setRegeneratingIndex(null);
    setEditingVariation(null);
    setVariationView("gallery");
    setVariationDraft({ style: "premium_studio", headline: "", supporting_text: "", cta: "", badge: "" });
    setJobId(null);
    setResult(null);
    setHeadline("");
    setCaption("");
    setProfessionalDescription("");
    setError(null);
    setFieldErrors({});
    setUploadNotice(null);
    setStatusNotice(null);
    urlsRef.current.clear();
    runTokenRef.current += 1;
    variationTokenRef.current += 1;
    analyzeTokenRef.current += 1;
  };

  const handleGenerate = async () => {
    const nextErrors: { images?: string; productName?: string } = {};
    if (!productImages.length) nextErrors.images = "Add at least one product photo before generating.";
    if (!productName.trim()) nextErrors.productName = "Enter a product name before generating.";
    if (nextErrors.images || nextErrors.productName) {
      setFieldErrors(nextErrors);
      setError(null);
      if (nextErrors.images) {
        scrollToField(productSectionRef.current, productUploadButtonRef.current);
      } else {
        scrollToField(productNameRef.current, productNameRef.current);
      }
      return;
    }
    if (priceErrorText) {
      setFieldErrors({});
      setError(priceErrorText);
      const invalidPrice = document.getElementById(priceErrors.original ? "original-price" : "discounted-price");
      scrollToField(invalidPrice ?? pricingSectionRef.current, invalidPrice);
      return;
    }
    if (platform === "custom") {
      const widthValue = Number(customWidth);
      const heightValue = Number(customHeight);
      if (
        !Number.isInteger(widthValue) ||
        !Number.isInteger(heightValue) ||
        widthValue < 400 ||
        heightValue < 400 ||
        widthValue > 2400 ||
        heightValue > 2400 ||
        widthValue * heightValue > 5_760_000
      ) {
        setFieldErrors({});
        setError("Custom size must use whole numbers between 400 and 2400 px (max 5.76 MP).");
        const customField = document.getElementById("custom-width");
        scrollToField(customField ?? pricingSectionRef.current, customField);
        return;
      }
    }
    if (accentColor && !/^#[0-9a-fA-F]{6}$/.test(accentColor)) {
      setError("Accent color must be a valid hex color.");
      return;
    }

    setFieldErrors({});
    setUploadNotice(null);
    setStatusNotice(null);

    const token = ++runTokenRef.current;
    const variationToken = ++variationTokenRef.current;
    setBusy(true);
    setError(null);
    setJobId(null);
    setStepIndex(0);

    const formData = new FormData();
    productImages.forEach((item, index) => {
      formData.append("product_images", item.file, item.file.name);
      if (index === 0) formData.append("file", item.file, item.file.name);
    });
    referenceImages.forEach((item) => formData.append("reference_wear_images", item.file, item.file.name));
    formData.append("product_name", productName.trim());
    formData.append("raw_description", rawDescription.trim());
    formData.append("language", language);
    formData.append("currency", currency);
    formData.append("original_price", originalPrice);
    formData.append("discounted_price", discountedPrice);
    formData.append("is_interactive", String(isInteractive));
    formData.append("style", style);
    formData.append("template", style);
    formData.append("platform", platform);
    formData.append("brand_name", brandName.trim());
    formData.append("accent_color", accentColor);
    formData.append("product_scale", String(productScale));
    formData.append("product_position", productPosition);
    formData.append("high_res", String(highRes));
    if (platform === "custom") {
      formData.append("custom_width", customWidth);
      formData.append("custom_height", customHeight);
    }
    if (logoFile) formData.append("logo", logoFile.file, logoFile.file.name);

    try {
      if (variationQuantity > 1) {
        formData.append("variation_count", String(variationQuantity));
        const response = await fetch(`${API_URL}/api/variations/generate`, { method: "POST", body: formData });
        const payload = (await response.json().catch(() => ({}))) as {
          variation_id?: string;
          detail?: string;
        };
        if (!response.ok || !payload.variation_id) {
          throw new Error(payload.detail || `Generation failed (${response.status})`);
        }
        const id = payload.variation_id;
        setVariationJob(null);
        setVariationError(null);
        setEditingVariation(null);
        const startedAt = Date.now();

        for (;;) {
          await new Promise((resolve) => window.setTimeout(resolve, 1500));
          if (runTokenRef.current !== token || variationTokenRef.current !== variationToken) return;
          if (Date.now() - startedAt > 240000) throw new Error("Generation timed out. Please try again.");

          const jobResponse = await fetch(`${API_URL}/api/variations/${id}`, { cache: "no-store" });
          const job = (await jobResponse.json().catch(() => ({}))) as VariationJob & { detail?: string };
          if (!jobResponse.ok) {
            throw new Error(job.detail || `Variation lookup failed (${jobResponse.status})`);
          }
          if (runTokenRef.current !== token || variationTokenRef.current !== variationToken) return;
          setVariationJob(job);
          const total = Math.max(1, job.variation_count || variationQuantity);
          const completed = (job.variations ?? []).filter((item) => item.status === "done").length;
          setStepIndex(Math.min(PROGRESS_STEPS.length - 1, 1 + Math.floor((completed / total) * 3)));

          if (job.status === "done") {
            let finalJob = job;
            const targetIndex =
              job.selected_variation_index ??
              (job.variations ?? []).find((item) => item.status === "done")?.variation_index;
            if (targetIndex != null) {
              try {
                const selectResponse = await fetch(`${API_URL}/api/variations/${id}/select`, {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ variation_index: targetIndex }),
                });
                if (selectResponse.ok) finalJob = (await selectResponse.json()) as VariationJob;
              } catch {
                // Keep the completed job if auto-selection cannot be saved.
              }
            }
            if (runTokenRef.current !== token || variationTokenRef.current !== variationToken) return;
            setVariationJob(finalJob);
            syncResultFromVariation(finalJob, targetIndex);
            setStepIndex(PROGRESS_STEPS.length - 1);
            break;
          }
          if (job.status === "error") {
            throw new Error(job.error || "The variation pipeline failed.");
          }
        }
      } else {
        const response = await fetch(`${API_URL}/api/generate`, { method: "POST", body: formData });
        const payload = (await response.json().catch(() => ({}))) as {
          job_id?: string;
          status?: string;
          detail?: string;
        };
        if (!response.ok || !payload.job_id) {
          throw new Error(payload.detail || `Generation failed (${response.status})`);
        }

        const id = payload.job_id;
        setJobId(id);
        setVariationJob(null);
        const startedAt = Date.now();

        for (let poll = 0; ; poll += 1) {
          await new Promise((resolve) => window.setTimeout(resolve, 1500));
          if (runTokenRef.current !== token) return;
          if (Date.now() - startedAt > 240000) throw new Error("Generation timed out. Please try again.");

          const jobResponse = await fetch(`${API_URL}/api/jobs/${id}`, { cache: "no-store" });
          const job = (await jobResponse.json()) as JobResponse;
          if (!jobResponse.ok) throw new Error(job.error || `Job lookup failed (${jobResponse.status})`);

          setStepIndex(Math.min(poll, PROGRESS_STEPS.length - 1));

          if (job.status === "done") {
            setResult(job);
            setAiWarningDismissed(false);
            setHeadline(job.headline ?? "");
            setCaption(job.caption ?? "");
            setProfessionalDescription(job.professional_description ?? "");
            setCompareValue(50);
            break;
          }
          if (job.status === "error") {
            throw new Error(job.error || "The generation pipeline failed.");
          }
        }
      }
    } catch (generateError) {
      if (runTokenRef.current === token && variationTokenRef.current === variationToken) {
        setError(generateError instanceof Error ? generateError.message : "Something went wrong. Please try again.");
      }
    } finally {
      if (runTokenRef.current === token) setBusy(false);
    }
  };

  const exportLinks = useMemo<ExportFormat[]>(() => {
    if (!result) return [];
    if (result.exports && result.exports.length > 0) return result.exports;
    const links: ExportFormat[] = [];
    if (result.ad_url) {
      links.push({
        format: "png",
        label: `PNG · ${result.width ?? "ad"}×${result.height ?? "ad"}`,
        url: result.ad_url,
        width: result.width ?? 0,
        height: result.height ?? 0,
        mime_type: "image/png",
      });
    }
    if (result.ad_jpeg_url) {
      links.push({
        format: "jpeg",
        label: `JPG · ${result.width ?? "ad"}×${result.height ?? "ad"}`,
        url: result.ad_jpeg_url,
        width: result.width ?? 0,
        height: result.height ?? 0,
        mime_type: "image/jpeg",
      });
    }
    return links;
  }, [result]);

  const downloadExport = async (url: string, filename: string, key: string) => {
    if (!url) return;
    const targetUrl = absoluteUrl(url);
    setIsDownloading(true);
    setDownloadingKey(key);
    try {
      const response = await fetch(targetUrl);
      const blob = await response.blob();
      const objectUrl = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = objectUrl;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch {
      window.open(targetUrl, "_blank", "noopener,noreferrer");
    } finally {
      setIsDownloading(false);
      setDownloadingKey(null);
    }
  };

  const downloadAd = async () => {
    if (!afterUrl) return;
    const primary = exportLinks.find((item) => item.format === "png") ?? exportLinks[0];
    const url = primary?.url ?? afterUrl;
    const extension = (primary?.format ?? "png").includes("jpeg") ? "jpg" : "png";
    await downloadExport(url, `ad-bloom-${jobId || Date.now()}.${extension}`, "primary");
  };

  const exportExtension = (item: ExportFormat) =>
    item.format.includes("jpeg") || item.mime_type === "image/jpeg" ? "jpg" : "png";

  const shareOnWhatsApp = () => {
    const original = Number(originalPrice);
    const discountedText = discountedPrice || (result?.discounted_price ?? "");
    const discounted = Number(discountedText);
    const priceText =
      Number.isFinite(original) && Number.isFinite(discounted) && original > discounted
        ? `${currency} ${discounted.toLocaleString()} (was ${currency} ${original.toLocaleString()})`
        : discountedText
          ? `${currency} ${discounted.toLocaleString()}`
          : priceLabel;
    const text = `*${displayHeadline || productName}*\n\n${displayCaption}\n\nPrice: ${priceText}\n${displayHashtags.join(" ")}`;
    window.open(`https://wa.me/?text=${encodeURIComponent(text)}`, "_blank", "noopener,noreferrer");
  };

  return (
    <main className="min-h-screen px-4 py-6 pb-28 sm:px-6 lg:h-dvh lg:overflow-hidden lg:px-8 lg:pb-6">
      <div className="mx-auto max-w-[1600px] lg:flex lg:h-full lg:flex-col">
        <header className="mb-5 flex h-12 shrink-0 items-center gap-3 rounded-2xl border border-slate-800/80 bg-slate-900/60 px-4 backdrop-blur sm:h-14 sm:gap-4 sm:px-5">
          <h1 className="relative z-10 flex shrink-0 items-center">
            <Image
              src="/brand/logo-lockup.webp"
              alt="Ad Bloom — Create • Enhance • Grow"
              width={474}
              height={164}
              priority
              className="h-12 w-auto -translate-y-1.5 sm:h-16 sm:-translate-y-2"
            />
          </h1>
          <span className="hidden h-5 w-px shrink-0 bg-slate-700/80 sm:block" aria-hidden="true" />
          <p className="min-w-0 text-xs font-medium leading-snug tracking-wide text-slate-400 sm:text-sm">
            Create Professional Product Ads in Seconds
          </p>
          <ol className="ml-auto hidden shrink-0 items-center gap-2 md:flex" aria-label="How it works">
            {[
              ["1", "Upload"],
              ["2", "Style"],
              ["3", "Download"],
            ].map(([step, label], index) => (
              <li key={label} className="flex items-center gap-2">
                {index > 0 && <span className="h-px w-4 bg-slate-700" aria-hidden="true" />}
                <span className="flex h-4 w-4 items-center justify-center rounded-full border border-slate-700 bg-slate-800/70 font-mono text-[9px] font-semibold text-emerald-300">
                  {step}
                </span>
                <span className="text-[11px] font-medium text-slate-400">{label}</span>
              </li>
            ))}
          </ol>
        </header>

        <div className="grid gap-6 lg:min-h-0 lg:flex-1 lg:grid-cols-[minmax(380px,440px)_minmax(0,1fr)] lg:grid-rows-[minmax(0,1fr)]">
          <section aria-busy={busy} className={`${panelClass} flex flex-col overflow-hidden lg:min-h-0`}>
            <div ref={controlsScrollRef} className="min-h-0 flex-1 p-5 sm:p-6 lg:overflow-y-auto lg:overscroll-contain">
              <ol className="mb-5 grid grid-cols-2 gap-1.5 sm:grid-cols-4" aria-label="Campaign steps">
                {steps.map((step, index) => {
                  const active = index === navStep;
                  return (
                    <li key={step.label} className="min-w-0">
                      <button
                        type="button"
                        onClick={() => scrollToStep(index)}
                        aria-current={active ? "step" : undefined}
                        aria-label={`${step.label}${step.done ? " (completed)" : ""}`}
                        className={`${focusRing} flex w-full items-center gap-1.5 rounded-lg border px-2 py-1.5 text-left text-[10px] font-semibold transition ${
                          active
                            ? "border-emerald-400/60 bg-slate-800/80 text-slate-100 shadow-[0_0_0_1px_rgba(52,211,153,.15)]"
                            : step.done
                              ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-200 hover:border-emerald-400/50"
                              : "border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                        }`}
                      >
                        <span
                          className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[9px] ${
                            step.done
                              ? "bg-emerald-400 text-slate-950"
                              : active
                                ? "bg-slate-600 text-white"
                                : "bg-slate-800 text-slate-400"
                          }`}
                        >
                          {step.done ? <IconCheck className="h-2.5 w-2.5" /> : index + 1}
                        </span>
                        <span className="truncate">{step.label}</span>
                      </button>
                    </li>
                  );
                })}
              </ol>

              {(draftRestored || draftSaved) && (
                <p
                  className="mb-4 flex items-center gap-1.5 text-[11px] text-slate-400"
                  role="status"
                  aria-live="polite"
                >
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${draftRestored ? "bg-sky-400" : "bg-emerald-400"}`}
                  />
                  {draftRestored ? "Draft restored from this device." : "Draft saved on this device."}
                </p>
              )}

            <div ref={productSectionRef} className="scroll-mt-6">
              <SectionLabel
                step="01"
                title="Product photos"
                hint={`${productImages.length}/${MAX_IMAGES} · Front · Side · Back · Detail`}
              />
              <div
                onDragEnter={(event) => {
                  event.preventDefault();
                  productDragDepth.current += 1;
                  setDraggingProduct(true);
                }}
                onDragOver={(event) => {
                  event.preventDefault();
                }}
                onDragLeave={(event) => {
                  event.preventDefault();
                  productDragDepth.current = Math.max(0, productDragDepth.current - 1);
                  if (productDragDepth.current === 0) setDraggingProduct(false);
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  productDragDepth.current = 0;
                  setDraggingProduct(false);
                  addProductFiles(Array.from(event.dataTransfer.files));
                }}
                className={`rounded-2xl border transition duration-200 ${
                  fieldErrors.images
                    ? "border-red-400/60 bg-red-500/5"
                    : draggingProduct
                      ? "border-emerald-400/80 bg-emerald-400/[0.07] shadow-[0_0_0_4px_rgba(52,211,153,.08)]"
                      : productImages.length > 0
                        ? "border-solid border-slate-800 bg-slate-950/35"
                        : "border-dashed border-slate-700/90 bg-gradient-to-br from-slate-900/70 via-slate-950/50 to-emerald-950/20"
                } ${productImages.length === 0 ? "p-4 sm:p-5" : "p-3"}`}
              >
                {productImages.length === 0 ? (
                  <button
                    ref={productUploadButtonRef}
                    type="button"
                    onClick={() => productInputRef.current?.click()}
                    aria-invalid={Boolean(fieldErrors.images)}
                    aria-describedby="product-upload-hint product-upload-status"
                    className={`${focusRing} group flex w-full flex-col items-center gap-2 rounded-xl px-3 py-4 text-center transition hover:bg-slate-900/30`}
                  >
                    <span className="flex h-12 w-12 items-center justify-center rounded-2xl border border-emerald-400/25 bg-emerald-400/10 text-emerald-300 shadow-[0_0_28px_-8px_rgba(52,211,153,.55)] transition duration-200 group-hover:scale-105 group-hover:border-emerald-400/50">
                      <IconUpload className="h-5 w-5" />
                    </span>
                    <span className="text-sm font-semibold text-slate-100">Drop product photos or click to browse</span>
                    <span id="product-upload-hint" className="text-xs text-slate-400">
                      PNG, JPG or WEBP · up to {MAX_IMAGES} photos · max {MAX_FILE_MB}MB each
                    </span>
                    <span className="mt-1 inline-flex items-center gap-1.5 rounded-full border border-slate-700/80 bg-slate-900/70 px-2.5 py-1 text-[10px] font-medium text-slate-400">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                      Front · Side · Back · Detail
                    </span>
                  </button>
                ) : (
                  <div className="grid grid-cols-4 gap-2.5">
                    {productImages.map((item, index) => (
                      <div
                        key={item.id}
                        className="group relative aspect-square overflow-hidden rounded-xl border border-slate-700/80 bg-slate-900 shadow-[0_8px_24px_-16px_rgba(0,0,0,.9)]"
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={item.url}
                          alt={`${item.label} product view`}
                          className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.04]"
                        />
                        <span className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-slate-950/95 via-slate-950/55 to-transparent px-1.5 pb-1.5 pt-6 text-center text-[10px] font-semibold tracking-wide text-slate-100">
                          {item.label || `Angle ${index + 1}`}
                        </span>
                        <div className="absolute inset-x-1 top-1 flex items-center justify-between opacity-100 transition sm:opacity-0 sm:group-hover:opacity-100 sm:group-focus-within:opacity-100">
                          <button
                            type="button"
                            onClick={() => {
                              replaceIdRef.current = item.id;
                              replaceInputRef.current?.click();
                            }}
                            className={`${focusRing} flex h-6 w-6 items-center justify-center rounded-lg bg-slate-950/75 text-slate-200 backdrop-blur transition hover:bg-emerald-500 hover:text-slate-950`}
                            aria-label={`Replace ${item.label} image`}
                            title="Replace image"
                          >
                            <IconRefresh className="h-3 w-3" />
                          </button>
                          <button
                            type="button"
                            onClick={() => removeProductImage(item.id)}
                            className={`${focusRing} flex h-6 w-6 items-center justify-center rounded-lg bg-slate-950/75 text-slate-200 backdrop-blur transition hover:bg-red-500 hover:text-white`}
                            aria-label={`Remove ${item.label} image`}
                          >
                            <IconTrash className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    ))}
                    {productImages.length < MAX_IMAGES && (
                      <AddPhotoTile onClick={() => productInputRef.current?.click()} count={productImages.length} max={MAX_IMAGES} />
                    )}
                  </div>
                )}
                <input
                  ref={productInputRef}
                  type="file"
                  accept="image/*"
                  multiple
                  className="hidden"
                  onChange={(event) => {
                    addProductFiles(Array.from(event.target.files ?? []));
                    event.target.value = "";
                  }}
                />
                <input
                  ref={replaceInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(event) => {
                    replaceProductImage(event.target.files);
                    event.target.value = "";
                  }}
                />

                <div id="product-upload-status" aria-live="polite">
                  {fieldErrors.images && <p className="mt-2 text-center text-xs text-red-300">{fieldErrors.images}</p>}
                  {uploadNotice && <p className="mt-2 text-center text-xs text-amber-300">{uploadNotice}</p>}
                </div>
              </div>
            </div>

            <div className="mt-6 space-y-5">
              <div ref={detailsSectionRef} className="scroll-mt-6">
                <SectionLabel step="02" title="Product details" hint="Name required" />
                <label className={labelClass} htmlFor="product-name">
                  Product Name <span className="text-red-300">*</span>
                </label>
                <input
                  ref={productNameRef}
                  id="product-name"
                  className={`${inputClass} ${
                    fieldErrors.productName ? "border-red-400/70 focus:border-red-400 focus:ring-red-400/15" : ""
                  }`}
                  value={productName}
                  onChange={(event) => {
                    setProductName(event.target.value);
                    if (fieldErrors.productName) {
                      setFieldErrors((previous) => ({ ...previous, productName: undefined }));
                    }
                  }}
                  aria-invalid={Boolean(fieldErrors.productName)}
                  aria-describedby={fieldErrors.productName ? "product-name-error" : undefined}
                  placeholder="e.g. Chrono Edge Luxury Watch"
                />
                {fieldErrors.productName && (
                  <p id="product-name-error" className="mt-1.5 text-xs text-red-300">
                    {fieldErrors.productName}
                  </p>
                )}
              </div>

              <div>
                <label className={labelClass} htmlFor="raw-description">Rough Product Notes</label>
                <textarea
                  id="raw-description"
                  dir="auto"
                  className={`${inputClass} min-h-[84px] resize-y`}
                  value={rawDescription}
                  onChange={(event) => setRawDescription(event.target.value)}
                  placeholder="Materials, features, warranty, audience…"
                />
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className={labelClass} htmlFor="brand-name">Brand Name · Optional</label>
                  <input
                    id="brand-name"
                    className={inputClass}
                    value={brandName}
                    onChange={(event) => setBrandName(event.target.value)}
                    placeholder="Leave blank to read visible brand"
                  />
                  <p className="mt-1 text-[10px] leading-relaxed text-slate-500">
                    A legible brand on the product photo is authoritative to protect product identity.
                  </p>
                </div>
                <div>
                  <span className={labelClass}>Brand Logo · Optional</span>
                  {logoFile ? (
                    <div className="flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-950/60 p-2">
                      <span className="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-lg bg-slate-800 p-1">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={logoFile.url} alt="Brand logo preview" className="max-h-full max-w-full object-contain" />
                      </span>
                      <span className="min-w-0 flex-1 truncate text-[11px] text-slate-300">{logoFile.file.name}</span>
                      <button
                        type="button"
                        onClick={removeLogo}
                        aria-label="Remove brand logo"
                        className={`${focusRing} flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-slate-300 transition hover:bg-red-500 hover:text-white`}
                      >
                        <IconTrash className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => logoInputRef.current?.click()}
                      className={`${focusRing} flex w-full items-center gap-2 rounded-xl border border-dashed border-slate-700 bg-slate-950/40 px-3 py-2.5 text-left text-xs text-slate-300 transition hover:border-emerald-400/60 hover:bg-emerald-400/[0.05]`}
                    >
                      <IconUpload className="h-4 w-4 shrink-0 text-emerald-300" />
                      <span className="min-w-0 flex-1 truncate">Upload logo · transparent PNG recommended</span>
                    </button>
                  )}
                  <input
                    ref={logoInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="hidden"
                    onChange={(event) => {
                      setLogo(event.target.files?.[0] ?? null);
                      event.target.value = "";
                    }}
                  />
                </div>
              </div>

              <div ref={pricingSectionRef} className="scroll-mt-6">
                <SectionLabel step="03" title="Pricing & discount" hint="Optional" />
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-[88px_minmax(0,1fr)_minmax(0,1fr)] sm:gap-2">
                  <div>
                    <label className={labelClass} htmlFor="currency">Currency</label>
                    <select
                      id="currency"
                      className={inputClass}
                      value={currency}
                      onChange={(event) => setCurrency(event.target.value)}
                    >
                      {CURRENCIES.map((item) => (
                        <option key={item} value={item}>{item}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className={labelClass} htmlFor="original-price">Original price</label>
                    <input
                      id="original-price"
                      className={`${inputClass} tabular-nums px-2.5 text-[13px] placeholder:text-xs ${
                        priceErrors.original ? "border-red-400/70 focus:border-red-400 focus:ring-red-400/15" : ""
                      }`}
                      inputMode="decimal"
                      value={originalPrice}
                      onChange={(event) => setOriginalPrice(event.target.value)}
                      placeholder="Original price"
                      aria-invalid={Boolean(priceErrors.original)}
                      aria-describedby={priceErrorText ? "pricing-error" : undefined}
                    />
                  </div>
                  <div>
                    <label className={labelClass} htmlFor="discounted-price">Discounted price</label>
                    <input
                      id="discounted-price"
                      className={`${inputClass} tabular-nums px-2.5 text-[13px] placeholder:text-xs ${
                        priceErrors.discounted ? "border-red-400/70 focus:border-red-400 focus:ring-red-400/15" : ""
                      }`}
                      inputMode="decimal"
                      value={discountedPrice}
                      onChange={(event) => setDiscountedPrice(event.target.value)}
                      placeholder="Discounted price"
                      aria-invalid={Boolean(priceErrors.discounted)}
                      aria-describedby={priceErrorText ? "pricing-error" : undefined}
                    />
                  </div>
                </div>
                {priceErrorText && (
                  <p
                    id="pricing-error"
                    role={priceErrors.compare ? "status" : "alert"}
                    className={`mt-2 text-[11px] leading-relaxed ${
                      priceErrors.compare ? "text-amber-300" : "text-red-300"
                    }`}
                  >
                    {priceErrorText}
                  </p>
                )}
              </div>

              <div>
                <SectionLabel step="04" title="Human interaction" hint="Optional" />
                <div className={subPanelClass}>
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="text-sm font-medium text-slate-100">Show a model using the product</p>
                      <p className="mt-0.5 text-xs text-slate-400">Wearing, holding or naturally using it.</p>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={isInteractive}
                      aria-label="Human interaction mode"
                      onClick={() => setIsInteractive((value) => !value)}
                      className={`${focusRing} relative h-6 w-11 shrink-0 rounded-full transition ${isInteractive ? "bg-emerald-500" : "bg-slate-700"}`}
                    >
                      <span
                        className={`absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all ${
                          isInteractive ? "left-[22px]" : "left-0.5"
                        }`}
                      />
                    </button>
                  </div>
                  <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
                    Studio Mode (off) composites your exact product cutout. Lifestyle Mode (on) generates an AI background
                    scene when available and may alter context, so review the result before publishing.
                  </p>
                  {isInteractive && (
                    <p className="mt-2 rounded-lg border border-amber-400/25 bg-amber-400/[0.07] px-2.5 py-2 text-[10px] leading-relaxed text-amber-200/90">
                      AI lifestyle scene generation is enabled. If the image provider is unavailable, a local scene is
                      composed with your exact product cutout instead.
                    </p>
                  )}

                  <div className={`grid transition-all duration-300 ${isInteractive ? "mt-3 grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"}`}>
                    <div className="overflow-hidden">
                      <div
                        onDragEnter={(event) => {
                          event.preventDefault();
                          referenceDragDepth.current += 1;
                          setDraggingReference(true);
                        }}
                        onDragOver={(event) => {
                          event.preventDefault();
                        }}
                        onDragLeave={(event) => {
                          event.preventDefault();
                          referenceDragDepth.current = Math.max(0, referenceDragDepth.current - 1);
                          if (referenceDragDepth.current === 0) setDraggingReference(false);
                        }}
                        onDrop={(event) => {
                          event.preventDefault();
                          referenceDragDepth.current = 0;
                          setDraggingReference(false);
                          addReferenceFiles(Array.from(event.dataTransfer.files));
                        }}
                        className={`mt-3 rounded-xl border p-3 transition duration-200 ${
                          draggingReference
                            ? "border-emerald-400/80 bg-emerald-400/[0.07] shadow-[0_0_0_4px_rgba(52,211,153,.08)]"
                            : referenceImages.length > 0
                              ? "border-solid border-slate-800 bg-slate-950/40"
                              : "border-dashed border-slate-700 bg-slate-900/50"
                        }`}
                      >
                        {referenceImages.length === 0 ? (
                          <>
                            <button
                              type="button"
                              onClick={() => referenceInputRef.current?.click()}
                              className={`${focusRing} group flex w-full flex-col items-center gap-1.5 rounded-lg px-3 py-3 text-center transition hover:bg-slate-900/40`}
                            >
                              <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-400/25 bg-emerald-400/10 text-emerald-300 transition duration-200 group-hover:scale-105 group-hover:border-emerald-400/50">
                                <IconUpload className="h-4 w-4" />
                              </span>
                              <span className="text-xs font-semibold text-slate-200">Add reference wear photos</span>
                              <span className="text-[10px] text-slate-400">
                                Optional · up to {MAX_IMAGES} photos · drag &amp; drop or browse
                              </span>
                            </button>
                            <p className="mx-auto mt-1 max-w-md text-center text-[11px] leading-relaxed text-slate-400">
                              Upload photos showing how it&apos;s worn. Leave empty for laptops, books, or gadgets—AI will automatically show a model reading, typing, or using it.
                            </p>
                          </>
                        ) : (
                          <div className="grid grid-cols-4 gap-2.5">
                            {referenceImages.map((item) => (
                              <div key={item.id} className="group relative aspect-square overflow-hidden rounded-lg border border-slate-700/80 bg-slate-900">
                                {/* eslint-disable-next-line @next/next/no-img-element */}
                                <img src={item.url} alt="Reference wear" className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.04]" />
                                <button
                                  type="button"
                                  onClick={() => removeReferenceImage(item.id)}
                                  className={`${focusRing} absolute right-1 top-1 flex h-6 w-6 items-center justify-center rounded-lg bg-slate-950/75 text-slate-200 backdrop-blur transition hover:bg-red-500 hover:text-white sm:opacity-0 sm:group-hover:opacity-100 sm:group-focus-within:opacity-100`}
                                  aria-label="Remove reference image"
                                >
                                  <IconTrash className="h-3 w-3" />
                                </button>
                              </div>
                            ))}
                            {referenceImages.length < MAX_IMAGES && (
                              <AddPhotoTile onClick={() => referenceInputRef.current?.click()} count={referenceImages.length} max={MAX_IMAGES} />
                            )}
                          </div>
                        )}
                        <input
                          ref={referenceInputRef}
                          type="file"
                          accept="image/*"
                          multiple
                          className="hidden"
                          onChange={(event) => {
                            addReferenceFiles(Array.from(event.target.files ?? []));
                            event.target.value = "";
                          }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div>
                <SectionLabel
                  step="05"
                  title="Creative style"
                  hint={style === "auto" ? "Recommended" : TEMPLATE_LABELS[style]}
                />
                <div className="-mx-1 -my-1 flex snap-x snap-mandatory gap-1.5 overflow-x-auto px-1 py-1 pb-2 sm:mx-0 sm:my-0 sm:grid sm:grid-cols-3 sm:overflow-visible sm:px-0 sm:py-0 sm:pb-0">
                  {STYLES.map((item) => {
                    const selected = style === item.key;
                    return (
                      <button
                        key={item.key}
                        type="button"
                        aria-pressed={selected}
                        title={item.hint}
                        onClick={() => setStyle(item.key)}
                        className={`${focusRing} group relative min-w-[70px] shrink-0 basis-[calc((100%-1.5rem)/4)] snap-start overflow-hidden rounded-lg border text-center transition duration-200 sm:min-w-0 sm:basis-auto ${
                          selected
                            ? "border-emerald-400/80 bg-emerald-400/10 shadow-[0_0_0_1px_rgba(52,211,153,.25),0_10px_24px_-16px_rgba(52,211,153,.6)]"
                            : "border-slate-700/80 bg-slate-950/50 hover:-translate-y-0.5 hover:border-slate-500 hover:bg-slate-900/60"
                        }`}
                      >
                        <span className="relative block h-9 overflow-hidden sm:h-12">
                          <StyleArtifact kind={item.key} />
                          <span
                            className={`absolute inset-0 transition ${
                              selected ? "bg-transparent" : "bg-slate-950/25 group-hover:bg-transparent"
                            }`}
                          />
                        </span>
                        <span className="flex items-center justify-center gap-1 px-1 py-1.5">
                          <span className={`hidden h-1.5 w-1.5 shrink-0 rounded-full sm:block ${item.dot}`} />
                          <span className="truncate text-[9px] font-semibold leading-none text-slate-100 sm:text-[11px]">
                            {item.label}
                          </span>
                        </span>
                        {selected && (
                          <span className="absolute right-0.5 top-0.5 flex h-4 w-4 items-center justify-center rounded-full bg-emerald-400 text-slate-950 shadow-[0_2px_8px_rgba(0,0,0,.35)]">
                            <IconCheck className="h-2.5 w-2.5" />
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
                  {STYLES.find((item) => item.key === style)?.hint}
                </p>
                <div className={`${subPanelClass} mt-3 space-y-3`}>
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <p className="text-xs font-medium text-slate-200">Accent color · Optional</p>
                      <p className="mt-0.5 text-[10px] text-slate-500">Overrides the template&apos;s signature highlight.</p>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <label
                        className={`${focusRing} relative flex h-8 w-9 cursor-pointer items-center justify-center overflow-hidden rounded-lg border border-slate-700`}
                        style={{ backgroundColor: accentColor || undefined }}
                        title="Pick accent color"
                      >
                        {!accentColor && (
                          <span className="pointer-events-none text-[9px] font-semibold text-slate-400">Auto</span>
                        )}
                        <input
                          type="color"
                          aria-label="Accent color"
                          value={accentColor || "#c9a45c"}
                          onChange={(event) => setAccentColor(event.target.value)}
                          className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
                        />
                      </label>
                      {accentColor && (
                        <button
                          type="button"
                          onClick={() => setAccentColor("")}
                          className={`${focusRing} rounded-lg border border-slate-700 px-2 py-1.5 text-[10px] text-slate-400 transition hover:border-slate-500 hover:text-slate-100`}
                        >
                          Reset
                        </button>
                      )}
                    </div>
                  </div>
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <label className="text-xs font-medium text-slate-200" htmlFor="product-scale">Product size</label>
                      <span className="text-[10px] tabular-nums text-slate-400">
                        {Math.round(productScale * 100)}%
                      </span>
                    </div>
                    <input
                      id="product-scale"
                      type="range"
                      min={0.7}
                      max={1.15}
                      step={0.01}
                      value={productScale}
                      onChange={(event) => setProductScale(Number(event.target.value))}
                      className="mt-2 h-1.5 w-full cursor-pointer accent-emerald-400"
                    />
                    <div className="mt-1 flex justify-between text-[9px] text-slate-500">
                      <span>Smaller subject</span>
                      <span>Larger subject</span>
                    </div>
                  </div>
                  <div>
                    <label className={labelClass} htmlFor="product-position">Product position</label>
                    <select
                      id="product-position"
                      className={inputClass}
                      value={productPosition}
                      onChange={(event) => setProductPosition(event.target.value as ProductPosition)}
                    >
                      {POSITIONS.map((item) => (
                        <option key={item.key} value={item.key}>{item.label}</option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              <div>
                <SectionLabel
                  step="AI"
                  title="Creative Director"
                  hint={creativeAnalysis ? "Brief ready" : "Optional"}
                />
                <div className={subPanelClass}>
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="text-xs font-medium text-slate-200">Product analysis &amp; art direction</p>
                      <p className="mt-0.5 text-[10px] leading-relaxed text-slate-500">
                        Reads visible branding, features and recommends the strongest creative direction.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={handleAnalyzeCreative}
                      disabled={analyzing || busy}
                      className={`${focusRing} inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-emerald-400/40 bg-emerald-400/10 px-2.5 py-1.5 text-[11px] font-semibold text-emerald-200 transition hover:bg-emerald-400/20 disabled:cursor-not-allowed disabled:opacity-50`}
                    >
                      {analyzing ? (
                        <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-emerald-300/30 border-t-emerald-300" />
                      ) : (
                        <IconSpark className="h-3.5 w-3.5" />
                      )}
                      {analyzing ? "Analyzing…" : creativeAnalysis ? "Re-analyze" : "Analyze"}
                    </button>
                  </div>

                  {creativeError && (
                    <p role="alert" className="mt-2.5 rounded-lg border border-red-400/30 bg-red-500/10 px-2.5 py-2 text-[11px] leading-relaxed text-red-200">
                      {creativeError}
                    </p>
                  )}

                  {!creativeAnalysis && !analyzing && !creativeError && (
                    <p className="mt-2.5 text-[11px] leading-relaxed text-slate-500">
                      No brief yet. Analyze this product to see detected brand, features, a recommended style and
                      suggested art directions. You can still generate without running analysis.
                    </p>
                  )}

                  {creativeAnalysis && (
                    <div className="mt-3 space-y-3">
                      {creativeAnalysis.identity && (
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                          {creativeAnalysis.identity.authoritative_brand && (
                            <span className="rounded-full border border-emerald-400/30 bg-emerald-400/10 px-2 py-0.5 font-semibold text-emerald-200">
                              Brand · {creativeAnalysis.identity.authoritative_brand}
                            </span>
                          )}
                          {creativeAnalysis.identity.brand_source && (
                            <span className="rounded-full border border-slate-700/80 bg-slate-900/60 px-2 py-0.5 text-slate-400">
                              {creativeAnalysis.identity.brand_source}
                            </span>
                          )}
                          {creativeAnalysis.identity.brand_conflict_detected && (
                            <span className="rounded-full border border-amber-400/30 bg-amber-400/10 px-2 py-0.5 text-amber-200">
                              Resolved conflict:{" "}
                              {(creativeAnalysis.identity.conflict_terms ?? []).join(", ") || "conflicting name"} →{" "}
                              {creativeAnalysis.identity.authoritative_brand || "visible brand"}
                            </span>
                          )}
                        </div>
                      )}

                      {creativeRecommended && (
                        <div className="rounded-lg border border-emerald-400/25 bg-emerald-400/[0.06] p-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-emerald-300">
                              Recommended · {TEMPLATE_LABELS[creativeRecommended] ?? creativeRecommended}
                            </p>
                            <span className="rounded-full border border-emerald-400/25 bg-slate-950/40 px-2 py-0.5 font-mono text-[10px] text-emerald-200">
                              {Math.round((creativeAnalysis.confidence_score ?? 0) * 100)}% confidence
                            </span>
                          </div>
                          {creativeStrategy?.visual_mood && (
                            <p className="mt-1 text-[11px] leading-relaxed text-slate-300">
                              Mood · {creativeStrategy.visual_mood}
                            </p>
                          )}
                          {creativePalette.length > 0 && (
                            <div className="mt-1.5 flex flex-wrap items-center gap-1">
                              {creativePalette.slice(0, 5).map((color, colorIndex) => (
                                <span
                                  key={`${color}-${colorIndex}`}
                                  className="inline-flex items-center gap-1 rounded-full border border-slate-700/80 bg-slate-950/40 px-1.5 py-0.5 text-[10px] text-slate-300"
                                >
                                  <span
                                    className="h-2 w-2 rounded-full border border-white/20"
                                    style={{ backgroundColor: paletteColor(color) }}
                                  />
                                  {color}
                                </span>
                              ))}
                            </div>
                          )}
                          <div className="mt-2 flex flex-wrap gap-1.5">
                            <button
                              type="button"
                              onClick={() => applySuggestedStyle(creativeRecommended)}
                              className={`${focusRing} rounded-lg bg-emerald-400 px-2 py-1 text-[10px] font-bold text-slate-950 transition hover:bg-emerald-300`}
                            >
                              Use recommended style
                            </button>
                          </div>
                        </div>
                      )}

                      {(creativeProduct?.product_type || creativeProduct?.brand || creativeFeatures.length > 0) && (
                        <div className="space-y-1 text-[11px] leading-relaxed text-slate-400">
                          {(creativeProduct?.product_type || creativeProduct?.brand) && (
                            <p>
                              <span className="font-semibold uppercase tracking-[.12em] text-slate-500">Product · </span>
                              <span className="text-slate-200">
                                {[creativeProduct?.product_type, creativeProduct?.brand].filter(Boolean).join(" · ")}
                              </span>
                            </p>
                          )}
                          {creativeFeatures.length > 0 && (
                            <p>
                              <span className="font-semibold uppercase tracking-[.12em] text-slate-500">Features · </span>
                              <span className="text-slate-200">{creativeFeatures.slice(0, 3).join(" • ")}</span>
                            </p>
                          )}
                          {creativeStrategy?.target_audience && (
                            <p>
                              <span className="font-semibold uppercase tracking-[.12em] text-slate-500">Audience · </span>
                              <span className="text-slate-200">{creativeStrategy.target_audience}</span>
                            </p>
                          )}
                          {creativeStrategy?.composition_direction && (
                            <p>
                              <span className="font-semibold uppercase tracking-[.12em] text-slate-500">Composition · </span>
                              <span className="text-slate-200">{creativeStrategy.composition_direction}</span>
                            </p>
                          )}
                        </div>
                      )}

                      {creativeSuggested.length > 0 && (
                        <div>
                          <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-slate-500">
                            Suggested directions
                          </p>
                          <div className="mt-1.5 flex flex-wrap gap-1.5">
                            {creativeSuggested.map((key) => {
                              const label = TEMPLATE_LABELS[key] ?? key.replace(/_/g, " ");
                              const active = style === key;
                              return (
                                <button
                                  key={key}
                                  type="button"
                                  aria-pressed={active}
                                  onClick={() => applySuggestedStyle(key)}
                                  className={`${focusRing} rounded-lg border px-2 py-1 text-[10px] font-semibold transition ${
                                    active
                                      ? "border-emerald-400/70 bg-emerald-400/15 text-emerald-100"
                                      : "border-slate-700/80 bg-slate-950/40 text-slate-300 hover:border-slate-500 hover:text-white"
                                  }`}
                                >
                                  {label}
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {creativeAnalysis.warnings && creativeAnalysis.warnings.length > 0 && (
                        <ul className="space-y-1 rounded-lg border border-amber-400/25 bg-amber-400/[0.06] px-2.5 py-2 text-[10px] leading-relaxed text-amber-100/90">
                          {creativeAnalysis.warnings.map((warning, index) => (
                            <li key={`${warning}-${index}`}>• {warning}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  )}
                </div>
              </div>

              <div>
                <SectionLabel step="06" title="Format & language" />
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className={labelClass} htmlFor="platform">Platform Format</label>
                    <select
                      id="platform"
                      className={inputClass}
                      value={platform}
                      onChange={(event) => setPlatform(event.target.value as PlatformKey)}
                    >
                      {PLATFORMS.map((item) => (
                        <option key={item.key} value={item.key}>{item.label}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className={labelClass} htmlFor="language">Language</label>
                    <select
                      id="language"
                      className={inputClass}
                      value={language}
                      onChange={(event) => setLanguage(event.target.value as LanguageKey)}
                    >
                      {LANGUAGES.map((item) => (
                        <option key={item.key} value={item.key}>{item.label}</option>
                      ))}
                    </select>
                  </div>
                  {platform === "custom" && (
                    <>
                      <div>
                        <label className={labelClass} htmlFor="custom-width">Width (px)</label>
                        <input
                          id="custom-width"
                          type="number"
                          min={400}
                          max={2400}
                          step={1}
                          inputMode="numeric"
                          className={inputClass}
                          value={customWidth}
                          onChange={(event) => setCustomWidth(event.target.value)}
                        />
                      </div>
                      <div>
                        <label className={labelClass} htmlFor="custom-height">Height (px)</label>
                        <input
                          id="custom-height"
                          type="number"
                          min={400}
                          max={2400}
                          step={1}
                          inputMode="numeric"
                          className={inputClass}
                          value={customHeight}
                          onChange={(event) => setCustomHeight(event.target.value)}
                        />
                      </div>
                    </>
                  )}
                </div>
                <label className="mt-3 flex cursor-pointer items-start gap-2.5 rounded-xl border border-slate-700/80 bg-slate-950/40 px-3 py-2.5">
                  <input
                    type="checkbox"
                    checked={highRes}
                    onChange={(event) => setHighRes(event.target.checked)}
                    className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 accent-emerald-400"
                  />
                  <span>
                    <span className="block text-xs font-medium text-slate-200">High-resolution export</span>
                    <span className="mt-0.5 block text-[10px] leading-relaxed text-slate-500">
                      Adds upscaled 2× PNG and JPG files (up to 4096 px on the long edge).
                    </span>
                  </span>
                </label>
              </div>

              <div>
                <SectionLabel
                  step="07"
                  title="Ad variations"
                  hint={variationQuantity > 1 ? `${variationQuantity} art directions` : "Single ad"}
                />
                <div className="grid grid-cols-3 gap-2">
                  {VARIATION_OPTIONS.map((option) => {
                    const selected = variationQuantity === option.value;
                    return (
                      <button
                        key={option.value}
                        type="button"
                        aria-pressed={selected}
                        title={option.hint}
                        onClick={() => setVariationQuantity(option.value)}
                        className={`${focusRing} rounded-xl border px-2 py-2.5 text-center transition ${
                          selected
                            ? "border-emerald-400/80 bg-emerald-400/10 text-emerald-100 shadow-[0_0_0_1px_rgba(52,211,153,.2)]"
                            : "border-slate-700/80 bg-slate-950/50 text-slate-300 hover:border-slate-500 hover:text-white"
                        }`}
                      >
                        <span className="block text-[11px] font-semibold">{option.label}</span>
                      </button>
                    );
                  })}
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
                  {VARIATION_OPTIONS.find((option) => option.value === variationQuantity)?.hint} Each variation uses
                  a distinct template, palette, composition and copy while preserving your exact product pixels in
                  Studio Mode.
                </p>
                {isInteractive && variationQuantity > 1 && (
                  <p className="mt-2 rounded-lg border border-amber-400/25 bg-amber-400/[0.07] px-2.5 py-2 text-[10px] leading-relaxed text-amber-200/90">
                    Multi-variation runs always use Studio Mode so the product stays pixel-faithful. Turn off Human
                    interaction or choose Single to use Lifestyle Mode.
                  </p>
                )}
              </div>

              {error && (
                <div role="alert" className="rounded-xl border border-red-400/30 bg-red-500/10 px-3.5 py-3 text-xs leading-relaxed text-red-200">
                  {error}
                </div>
              )}

              {statusNotice && (
                <div
                  role="status"
                  aria-live="polite"
                  className="flex items-start gap-2 rounded-xl border border-slate-700/80 bg-slate-900/70 px-3.5 py-3 text-xs leading-relaxed text-slate-300"
                >
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                  <span className="flex-1">{statusNotice}</span>
                  <button
                    type="button"
                    onClick={() => setStatusNotice(null)}
                    aria-label="Dismiss notice"
                    className={`${focusRing} -m-1 rounded-md p-1 text-slate-500 transition hover:text-white`}
                  >
                    ×
                  </button>
                </div>
              )}
            </div>
            </div>

            <div className="relative hidden shrink-0 overflow-hidden border-t border-slate-800/80 bg-slate-950/80 px-4 pb-4 pt-3.5 backdrop-blur-xl lg:block">
              <div className="pointer-events-none absolute -top-14 left-1/2 h-24 w-3/4 -translate-x-1/2 rounded-full bg-emerald-400/15 blur-2xl" aria-hidden="true" />
              <div className="relative">
                <div className="mb-2.5 flex items-center justify-between gap-2">
                  <p className="flex min-w-0 items-center gap-1.5 text-[11px] font-medium text-slate-300" role="status" aria-live="polite">
                    <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${busy ? "animate-pulse bg-emerald-300" : hasImages && hasName ? "bg-emerald-400" : "bg-slate-500"}`} />
                    <span className="truncate">{busy ? PROGRESS_STEPS[stepIndex] : readiness}</span>
                  </p>
                  {busy ? (
                    <button
                      type="button"
                      onClick={cancelGeneration}
                      className={`${focusRing} shrink-0 rounded-md px-2 py-0.5 text-[10px] font-semibold text-slate-400 transition hover:text-white`}
                    >
                      Cancel request
                    </button>
                  ) : jobId && !result ? (
                    <span className="shrink-0 font-mono text-[10px] text-slate-500">{jobId.slice(0, 8)}</span>
                  ) : null}
                </div>
                {busy && (
                  <div className="mb-2.5 h-1.5 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-emerald-400 to-teal-400 transition-all duration-700"
                      style={{ width: `${18 + stepIndex * 19}%` }}
                    />
                  </div>
                )}
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={resetForm}
                    disabled={busy}
                    className={`${focusRing} group relative flex w-full items-center justify-center gap-2 overflow-hidden rounded-xl border border-slate-700/80 bg-slate-950/40 px-4 py-3 text-sm font-bold text-slate-300 transition hover:border-emerald-400/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-60`}
                  >
                    <IconRefresh className="h-4 w-4 shrink-0" />
                    <span className="relative tracking-tight">Start Fresh</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleGenerate}
                    disabled={busy}
                    className={`${focusRing} group relative flex w-full items-center justify-center gap-2 overflow-hidden rounded-xl border border-emerald-300/40 bg-gradient-to-r from-emerald-400 via-emerald-300 to-teal-400 px-4 py-3 text-sm font-bold text-slate-950 shadow-[0_12px_32px_-14px_rgba(52,211,153,.65),inset_0_1px_0_rgba(255,255,255,.45)] transition duration-200 hover:brightness-110 active:scale-[.99] disabled:cursor-not-allowed disabled:opacity-60 disabled:active:scale-100`}
                  >
                    <span className="pointer-events-none absolute inset-0 bg-gradient-to-b from-white/25 via-transparent to-transparent opacity-70" />
                    {busy && <span className="absolute inset-0 animate-shimmer bg-gradient-to-r from-transparent via-white/45 to-transparent" />}
                    <IconSpark className={`relative h-4 w-4 ${busy ? "animate-pulse" : "transition-transform duration-300 group-hover:rotate-12 group-hover:scale-110"}`} />
                    <span className="relative tracking-tight">{busy ? "Generating…" : generateLabel}</span>
                  </button>
                </div>
              </div>
            </div>
          </section>

          <section
            ref={resultSectionRef}
            id="result"
            aria-busy={busy}
            className={`${panelClass} scroll-mt-24 p-5 sm:p-6 lg:min-h-0 lg:overflow-y-auto lg:overscroll-contain`}
          >
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold tracking-tight text-white">Ad preview &amp; copy</h2>
                <p className="mt-0.5 text-xs text-slate-400">Preview, refine and export your finished creative.</p>
              </div>
              {result && (
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={downloadAd}
                    disabled={isDownloading || busy}
                    className={`${focusRing} inline-flex items-center gap-1.5 rounded-lg bg-emerald-400 px-3 py-2 text-xs font-bold text-slate-950 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-60`}
                  >
                    <IconDownload />
                    {isDownloading ? "Preparing…" : "Download Ad PNG"}
                  </button>
                  <button
                    type="button"
                    onClick={shareOnWhatsApp}
                    disabled={busy}
                    className={`${focusRing} inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/30 bg-emerald-400/10 px-3 py-2 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-400/20 disabled:cursor-not-allowed disabled:opacity-50`}
                  >
                    <IconShare />
                    Share on WhatsApp
                  </button>
                  {afterUrl && (
                    <a
                      href={afterUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      tabIndex={busy ? -1 : undefined}
                      aria-disabled={busy || undefined}
                      className={`${focusRing} inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:border-emerald-400/40 hover:text-white ${
                        busy ? "pointer-events-none opacity-50" : ""
                      }`}
                    >
                      <IconExternal />
                      Open full size
                    </a>
                  )}
                  <button
                    type="button"
                    onClick={handleGenerate}
                    disabled={busy}
                    className={`${focusRing} inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/60 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:border-emerald-400/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-60`}
                  >
                    <IconRefresh />
                    Regenerate
                  </button>
                </div>
              )}
            </div>

            {variationJob && (
              <div className="mb-5 rounded-2xl border border-slate-800/80 bg-slate-950/25 p-3 sm:p-4">
                <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h3 className="flex flex-wrap items-center gap-2 text-sm font-semibold tracking-tight text-white">
                      Creative variations
                      <span className="rounded-full border border-slate-700 bg-slate-900/70 px-2 py-0.5 font-mono text-[10px] font-normal text-slate-400">
                        {variationDoneCount}/{variationTotalCount} ready
                      </span>
                    </h3>
                    <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">
                      Compare distinct art directions. Every variation keeps the exact product pixels and detected
                      brand from your photo.
                    </p>
                  </div>
                  <div className="flex items-center gap-0.5 rounded-lg border border-slate-800 bg-slate-950/60 p-0.5">
                    {(["gallery", "compare"] as const).map((view) => (
                      <button
                        key={view}
                        type="button"
                        aria-pressed={variationView === view}
                        onClick={() => setVariationView(view)}
                        className={`${focusRing} rounded-md px-2.5 py-1 text-[10px] font-semibold capitalize transition ${
                          variationView === view
                            ? "bg-emerald-400/15 text-emerald-200"
                            : "text-slate-400 hover:text-white"
                        }`}
                      >
                        {view === "gallery" ? "Gallery" : "Compare view"}
                      </button>
                    ))}
                  </div>
                </div>

                {variationError && (
                  <div
                    role="alert"
                    className="mb-3 flex items-start justify-between gap-2 rounded-xl border border-red-400/30 bg-red-500/10 px-3 py-2 text-[11px] leading-relaxed text-red-200"
                  >
                    <span>{variationError}</span>
                    <button
                      type="button"
                      onClick={() => setVariationError(null)}
                      className={`${focusRing} shrink-0 rounded px-1 text-slate-400 hover:text-white`}
                      aria-label="Dismiss variation error"
                    >
                      ×
                    </button>
                  </div>
                )}

                <div
                  className={`grid gap-3 ${
                    variationView === "compare" ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1 sm:grid-cols-2 xl:grid-cols-3"
                  }`}
                >
                  {Array.from({ length: variationTotalCount }).map((_, index) => {
                    const item = (variationJob.variations ?? [])[index];
                    const status = item?.status ?? "pending";
                    const isSelected = selectedVariationIndex === index || Boolean(item?.selected);
                    const isRegen = regeneratingIndex === index;
                    const isWorking = status === "pending" || status === "rendering";
                    const styleLabel =
                      item?.style_label ||
                      item?.template_label ||
                      TEMPLATE_LABELS[item?.style ?? ""] ||
                      (item?.style ? item.style.replace(/_/g, " ") : "Variation");
                    const concept = item?.concept || item?.visual_mood || "Creative direction";
                    const explanation =
                      item?.explanation || [item?.composition, item?.typography].filter(Boolean).join(" · ");
                    const score = item?.quality_score ?? item?.validation?.score ?? null;
                    const measuredScore = typeof score === "number" ? Math.round(score) : null;
                    const palette = item?.color_palette ?? [];
                    const editOpen = editingVariation === index;
                    const hasPreview =
                      Boolean(item?.ad_url) && status !== "pending" && status !== "error";

                    return (
                      <article
                        key={index}
                        className={`flex min-w-0 flex-col overflow-hidden rounded-xl border transition ${
                          isSelected
                            ? "border-emerald-400/70 bg-emerald-400/[0.05] shadow-[0_0_0_1px_rgba(52,211,153,.18)]"
                            : "border-slate-800 bg-slate-900/40"
                        }`}
                      >
                        <div className="relative aspect-[4/5] w-full overflow-hidden border-b border-slate-800/80 bg-gradient-to-br from-slate-900/80 to-slate-950">
                          {hasPreview && item?.ad_url ? (
                            <button
                              type="button"
                              onClick={() => handleSelectVariation(index)}
                              disabled={regeneratingIndex !== null || busy || !item || item.status !== "done"}
                              className={`${focusRing} group block h-full w-full cursor-pointer disabled:cursor-default`}
                              aria-label={`Select ${styleLabel} variation ${index + 1}`}
                            >
                              {/* eslint-disable-next-line @next/next/no-img-element */}
                              <img
                                src={absoluteUrl(item.ad_url)}
                                alt={`${styleLabel} ad variation ${index + 1}`}
                                className="h-full w-full object-contain p-1.5 transition duration-300 group-hover:scale-[1.015]"
                              />
                              <span className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950/45 via-transparent to-slate-950/15 opacity-0 transition group-hover:opacity-100" />
                            </button>
                          ) : isWorking ? (
                            <div className="flex h-full flex-col items-center justify-center gap-2 px-4 text-center">
                              <span className="h-9 w-9 animate-spin rounded-full border-2 border-emerald-400/25 border-t-emerald-400" />
                              <p className="text-[11px] font-semibold text-emerald-200">
                                {status === "rendering" ? "Rendering this direction…" : "Queued for rendering…"}
                              </p>
                              {item?.style_label && (
                                <p className="text-[10px] text-slate-500">{item.style_label}</p>
                              )}
                            </div>
                          ) : (
                            <div className="flex h-full flex-col items-center justify-center gap-2 px-4 text-center">
                              <span className="flex h-9 w-9 items-center justify-center rounded-full border border-red-400/30 bg-red-500/10 text-sm font-bold text-red-300">
                                !
                              </span>
                              <p className="text-[11px] font-semibold text-red-200">Variation failed</p>
                              <p className="max-w-[220px] text-[10px] leading-relaxed text-slate-400">
                                {item?.error || "No preview was produced."}
                              </p>
                            </div>
                          )}

                          {status === "done" && (
                            <>
                              <span className="pointer-events-none absolute left-2 top-2 rounded-full bg-slate-950/80 px-2 py-0.5 text-[9px] font-bold uppercase tracking-wider text-slate-200 backdrop-blur">
                                V{index + 1} · {styleLabel}
                              </span>
                              <span
                                className={`pointer-events-none absolute right-2 top-2 rounded-full px-2 py-0.5 text-[9px] font-bold uppercase tracking-wider backdrop-blur ${
                                  isSelected
                                    ? "bg-emerald-400/95 text-slate-950"
                                    : "bg-slate-950/75 text-slate-300"
                                }`}
                              >
                                {isSelected ? "Selected" : "Ready"}
                              </span>
                            </>
                          )}

                          {(isRegen || (status === "rendering" && hasPreview)) && (
                            <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-2 bg-slate-950/75 px-4 text-center backdrop-blur-[1px]">
                              <span className="h-8 w-8 animate-spin rounded-full border-2 border-emerald-400/30 border-t-emerald-400" />
                              <p className="text-[11px] font-semibold text-emerald-200">Regenerating variation…</p>
                            </div>
                          )}
                        </div>

                        <div className="flex flex-1 flex-col gap-2 p-3">
                          <div className="flex items-start justify-between gap-2">
                            <div className="min-w-0">
                              <p className="truncate text-xs font-semibold text-white">{styleLabel}</p>
                              <p className="mt-0.5 text-[10px] font-medium uppercase tracking-[.12em] text-emerald-300/80">
                                {concept}
                              </p>
                            </div>
                            {palette.length > 0 && (
                              <div className="flex shrink-0 -space-x-1">
                                {palette.slice(0, 4).map((color, colorIndex) => (
                                  <span
                                    key={`${color}-${colorIndex}`}
                                    title={color}
                                    className="h-3.5 w-3.5 rounded-full border border-slate-950"
                                    style={{ backgroundColor: paletteColor(color) }}
                                  />
                                ))}
                              </div>
                            )}
                          </div>

                          {explanation && (
                            <p className="text-[10px] leading-relaxed text-slate-400">{explanation}</p>
                          )}

                          {status === "done" ? (
                            <>
                              <div className="space-y-1 rounded-lg border border-slate-800/80 bg-slate-950/40 p-2">
                                <p className="line-clamp-2 text-[11px] font-semibold leading-snug text-slate-100">
                                  {item?.headline || "No headline"}
                                </p>
                                {item?.supporting_text && (
                                  <p className="line-clamp-1 text-[10px] text-slate-400">{item.supporting_text}</p>
                                )}
                                <div className="flex flex-wrap gap-1 pt-0.5">
                                  {item?.cta && (
                                    <span className="rounded-full bg-emerald-400/10 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200">
                                      CTA · {item.cta}
                                    </span>
                                  )}
                                  {item?.badge && (
                                    <span className="rounded-full bg-slate-800 px-1.5 py-0.5 text-[9px] text-slate-300">
                                      {item.badge}
                                    </span>
                                  )}
                                  {item?.discount_badge && (
                                    <span className="rounded-full bg-amber-400/15 px-1.5 py-0.5 text-[9px] font-semibold text-amber-200">
                                      {item.discount_badge}
                                    </span>
                                  )}
                                </div>
                              </div>

                              <div className="flex flex-wrap items-center justify-between gap-1.5 text-[10px]">
                                <span
                                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-semibold ${
                                    item?.validation?.passed
                                      ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-200"
                                      : "border-amber-400/30 bg-amber-400/10 text-amber-200"
                                  }`}
                                >
                                  <span
                                    className={`h-1.5 w-1.5 rounded-full ${
                                      item?.validation?.passed ? "bg-emerald-400" : "bg-amber-400"
                                    }`}
                                  />
                                  Measured {measuredScore != null ? `${measuredScore}/100` : "pending"}
                                </span>
                                <span className="text-slate-500">Subjective · concept &amp; appeal</span>
                              </div>
                            </>
                          ) : status === "error" ? (
                            <p
                              role="alert"
                              className="rounded-lg border border-red-400/25 bg-red-500/10 px-2 py-1.5 text-[10px] leading-relaxed text-red-200"
                            >
                              {item?.error || "Variation failed."}
                            </p>
                          ) : null}

                          {editOpen && item ? (
                            <div className="mt-auto space-y-2 rounded-lg border border-slate-800 bg-slate-950/50 p-2.5">
                              <div>
                                <label className="mb-1 block text-[9px] font-semibold uppercase tracking-[.12em] text-slate-400" htmlFor={`variation-style-${index}`}>
                                  Style
                                </label>
                                <select
                                  id={`variation-style-${index}`}
                                  className={compactInputClass}
                                  value={variationDraft.style}
                                  disabled={isRegen}
                                  onChange={(event) =>
                                    setVariationDraft((previous) => ({ ...previous, style: event.target.value }))
                                  }
                                >
                                  {VARIATION_STYLE_OPTIONS.map((option) => (
                                    <option key={option.key} value={option.key}>
                                      {option.label}
                                    </option>
                                  ))}
                                </select>
                              </div>
                              <div>
                                <label className="mb-1 block text-[9px] font-semibold uppercase tracking-[.12em] text-slate-400" htmlFor={`variation-headline-${index}`}>
                                  Headline
                                </label>
                                <input
                                  id={`variation-headline-${index}`}
                                  className={compactInputClass}
                                  value={variationDraft.headline}
                                  disabled={isRegen}
                                  onChange={(event) =>
                                    setVariationDraft((previous) => ({ ...previous, headline: event.target.value }))
                                  }
                                />
                              </div>
                              <div>
                                <label className="mb-1 block text-[9px] font-semibold uppercase tracking-[.12em] text-slate-400" htmlFor={`variation-supporting-${index}`}>
                                  Supporting line
                                </label>
                                <input
                                  id={`variation-supporting-${index}`}
                                  className={compactInputClass}
                                  value={variationDraft.supporting_text}
                                  disabled={isRegen}
                                  onChange={(event) =>
                                    setVariationDraft((previous) => ({
                                      ...previous,
                                      supporting_text: event.target.value,
                                    }))
                                  }
                                />
                              </div>
                              <div className="grid grid-cols-2 gap-2">
                                <div>
                                  <label className="mb-1 block text-[9px] font-semibold uppercase tracking-[.12em] text-slate-400" htmlFor={`variation-cta-${index}`}>
                                    CTA
                                  </label>
                                  <input
                                    id={`variation-cta-${index}`}
                                    className={compactInputClass}
                                    value={variationDraft.cta}
                                    disabled={isRegen}
                                    onChange={(event) =>
                                      setVariationDraft((previous) => ({ ...previous, cta: event.target.value }))
                                    }
                                  />
                                </div>
                                <div>
                                  <label className="mb-1 block text-[9px] font-semibold uppercase tracking-[.12em] text-slate-400" htmlFor={`variation-badge-${index}`}>
                                    Badge
                                  </label>
                                  <input
                                    id={`variation-badge-${index}`}
                                    className={compactInputClass}
                                    placeholder="Optional"
                                    value={variationDraft.badge}
                                    disabled={isRegen}
                                    onChange={(event) =>
                                      setVariationDraft((previous) => ({ ...previous, badge: event.target.value }))
                                    }
                                  />
                                </div>
                              </div>
                              <div className="flex flex-wrap gap-1.5 pt-0.5">
                                <button
                                  type="button"
                                  onClick={() => regenerateVariation(index, variationDraft)}
                                  disabled={regeneratingIndex !== null || busy}
                                  className={`${focusRing} inline-flex items-center gap-1 rounded-lg bg-emerald-400 px-2.5 py-1.5 text-[10px] font-bold text-slate-950 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-50`}
                                >
                                  <IconRefresh className="h-3 w-3" />
                                  {isRegen ? "Regenerating…" : "Apply & regenerate"}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setEditingVariation(null)}
                                  disabled={isRegen}
                                  className={`${focusRing} rounded-lg border border-slate-700 bg-slate-800/60 px-2.5 py-1.5 text-[10px] font-semibold text-slate-300 transition hover:text-white disabled:cursor-not-allowed disabled:opacity-50`}
                                >
                                  Cancel
                                </button>
                              </div>
                              <p className="text-[9px] leading-relaxed text-slate-500">
                                Regenerates only this variation; other art directions stay untouched.
                              </p>
                            </div>
                          ) : (
                            <div className="mt-auto flex flex-wrap gap-1.5 pt-1">
                              {status === "done" && (
                                <>
                                  <button
                                    type="button"
                                    onClick={() => handleSelectVariation(index)}
                                    disabled={isSelected || regeneratingIndex !== null || busy}
                                    className={`${focusRing} inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[10px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-60 ${
                                      isSelected
                                        ? "border-emerald-400/50 bg-emerald-400/15 text-emerald-200"
                                        : "border-slate-700 bg-slate-800/60 text-slate-300 hover:border-emerald-400/40 hover:text-white"
                                    }`}
                                  >
                                    {isSelected ? (
                                      <>
                                        <IconCheck className="h-3 w-3" />
                                        Selected
                                      </>
                                    ) : (
                                      "Select"
                                    )}
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => item && beginEditVariation(item)}
                                    disabled={regeneratingIndex !== null || busy}
                                    className={`${focusRing} inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/60 px-2 py-1 text-[10px] font-semibold text-slate-300 transition hover:border-emerald-400/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-60`}
                                  >
                                    Edit
                                  </button>
                                  {(item?.exports ?? [])
                                    .filter((entry) => entry.format === "png" || entry.format === "jpeg")
                                    .map((entry) => {
                                      const key = `var-${index}-${entry.format}`;
                                      return (
                                        <button
                                          key={key}
                                          type="button"
                                          disabled={isDownloading || regeneratingIndex !== null || busy}
                                          onClick={() =>
                                            downloadExport(
                                              entry.url,
                                              `ad-bloom-${variationJob.variation_id}-v${index + 1}.${exportExtension(entry)}`,
                                              key,
                                            )
                                          }
                                          className={`${focusRing} inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/60 px-2 py-1 text-[10px] font-semibold text-slate-300 transition hover:border-emerald-400/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-60`}
                                        >
                                          <IconDownload className="h-3 w-3" />
                                          {downloadingKey === key ? "…" : entry.format.toUpperCase()}
                                        </button>
                                      );
                                    })}
                                </>
                              )}
                              {status === "error" && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    regenerateVariation(index, {
                                      style: item?.style || "premium_studio",
                                      headline: item?.headline ?? "",
                                      supporting_text: item?.supporting_text ?? "",
                                      cta: item?.cta ?? "",
                                      badge: item?.badge ?? "",
                                    })
                                  }
                                  disabled={regeneratingIndex !== null || busy}
                                  className={`${focusRing} inline-flex items-center gap-1 rounded-lg border border-emerald-400/40 bg-emerald-400/10 px-2.5 py-1.5 text-[10px] font-semibold text-emerald-200 transition hover:bg-emerald-400/20 disabled:cursor-not-allowed disabled:opacity-60`}
                                >
                                  <IconRefresh className="h-3 w-3" />
                                  Retry
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      </article>
                    );
                  })}
                </div>
              </div>
            )}

            {result?.ai_warnings && result.ai_warnings.length > 0 && !aiWarningDismissed && (
              <div role="alert" className="mb-4 flex items-start justify-between gap-3 rounded-xl border border-amber-400/30 bg-amber-400/[0.10] px-3.5 py-3 text-amber-50">
                <div className="flex gap-2.5">
                  <span aria-hidden="true" className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-amber-400 text-xs font-black text-slate-950">!</span>
                  <div>
                    <p className="text-xs font-bold text-amber-200">AI quota or rate limit notice</p>
                    <ul className="mt-1 space-y-1 text-[11px] leading-relaxed text-amber-100/90">
                      {result.ai_warnings.map((warning, index) => (
                        <li key={`${warning}-${index}`}>{warning}</li>
                      ))}
                    </ul>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setAiWarningDismissed(true)}
                  className={`${focusRing} shrink-0 rounded-lg px-2 py-1 text-[11px] font-semibold text-amber-200 hover:bg-amber-400/10`}
                  aria-label="Dismiss AI warning"
                >
                  Dismiss
                </button>
              </div>
            )}

            <div className={`${subPanelClass} p-3 sm:p-4`}>
              {busy && !afterUrl ? (
                <div className="flex min-h-[min(62vh,560px)] items-center justify-center">
                  <div
                    className="relative overflow-hidden rounded-xl border border-slate-800 bg-slate-900/50 shadow-[0_24px_60px_-30px_rgba(0,0,0,.9)]"
                    style={comparisonStyle}
                  >
                    <div className="absolute inset-0 animate-pulse bg-gradient-to-br from-slate-800/70 via-slate-900 to-emerald-950/30" />
                    <div className="absolute left-4 top-4 h-6 w-24 rounded-full bg-slate-700/60" />
                    <div className="absolute left-1/2 top-1/2 h-32 w-32 -translate-x-1/2 -translate-y-1/2 rounded-[2rem] bg-slate-700/40" />
                    <div className="absolute inset-x-10 bottom-10 space-y-2.5">
                      <div className="h-4 w-2/3 rounded-full bg-slate-700/50" />
                      <div className="h-3 w-1/2 rounded-full bg-slate-700/35" />
                    </div>
                    <div className="absolute inset-0 flex flex-col items-center justify-center gap-2.5 bg-slate-950/45 px-4 text-center backdrop-blur-[1px]">
                      <span className="flex h-11 w-11 items-center justify-center rounded-full border border-emerald-400/30 bg-slate-950/70 text-emerald-300 shadow-[0_0_28px_-8px_rgba(52,211,153,.7)]">
                        <IconSpark className="h-5 w-5 animate-pulse" />
                      </span>
                      <p className="text-xs font-semibold text-emerald-200">Building your creative…</p>
                      <p className="max-w-[240px] text-[11px] leading-relaxed text-slate-400" role="status" aria-live="polite">
                        {PROGRESS_STEPS[stepIndex]}
                      </p>
                    </div>
                  </div>
                </div>
              ) : !afterUrl ? (
                error && !busy ? (
                  <div
                    role="alert"
                    className="relative flex min-h-[min(58vh,540px)] flex-col items-center justify-center overflow-hidden rounded-xl border border-red-400/30 bg-gradient-to-b from-red-950/30 via-slate-950/40 to-slate-950/60 px-6 text-center"
                  >
                    <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-red-400/30 bg-red-500/10 text-2xl font-bold text-red-300">
                      !
                    </div>
                    <h3 className="mt-4 text-base font-semibold tracking-tight text-white">Generation failed</h3>
                    <p className="mt-2 max-w-sm text-xs leading-relaxed text-red-200 sm:text-[13px]">{error}</p>
                    <button
                      type="button"
                      onClick={handleGenerate}
                      disabled={busy}
                      className={`${focusRing} mt-4 inline-flex items-center gap-1.5 rounded-lg bg-emerald-400 px-3 py-2 text-xs font-bold text-slate-950 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-60`}
                    >
                      <IconRefresh />
                      Try again
                    </button>
                  </div>
                ) : (
                <div className="relative flex h-[min(58vh,540px)] flex-col items-center justify-center overflow-hidden rounded-xl border border-slate-800/80 bg-gradient-to-b from-slate-900/50 via-slate-950/30 to-emerald-950/10 px-6 text-center">
                  <div
                    className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(148,163,184,0.10)_1px,transparent_1px)] [background-size:22px_22px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_72%)]"
                    aria-hidden="true"
                  />
                  <div className="pointer-events-none absolute -top-24 left-1/2 h-56 w-56 -translate-x-1/2 rounded-full bg-emerald-400/10 blur-3xl" aria-hidden="true" />
                  <div className="relative flex flex-col items-center">
                    <div className="relative flex h-16 w-16 items-center justify-center rounded-2xl border border-emerald-400/25 bg-gradient-to-br from-emerald-400/15 via-slate-900 to-slate-950 text-emerald-300 shadow-[0_18px_50px_-20px_rgba(52,211,153,.65)]">
                      <IconSpark className="h-7 w-7" />
                      <span className="absolute -right-1 -top-1 h-3 w-3 rounded-full border-2 border-slate-950 bg-emerald-400" />
                    </div>
                    <span className="mt-4 inline-flex items-center gap-1.5 rounded-full border border-slate-700/80 bg-slate-900/70 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[.16em] text-slate-400">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                      Creative preview
                    </span>
                    <h3 className="mt-3 text-base font-semibold tracking-tight text-white sm:text-lg">
                      Your ad preview will appear here
                    </h3>
                    <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-slate-400 sm:text-[13px]">
                      Add a product photo, pick a style, then press{" "}
                      <span className="font-semibold text-slate-200">{generateLabel}</span> to compare the raw shot
                      with your finished creative.
                    </p>
                    <div className="mt-4 flex flex-wrap items-center justify-center gap-1.5 text-[10px] font-medium text-slate-400">
                      {["Product photo", "Creative style", "Generate & compare"].map((label, index) => (
                        <span
                          key={label}
                          className="inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900/60 px-2.5 py-1"
                        >
                          <span className="font-mono text-[9px] font-semibold text-emerald-300">0{index + 1}</span>
                          {label}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
                )
              ) : (
                <div className="flex min-h-[min(62vh,560px)] items-center justify-center">
                  <div className="relative overflow-hidden rounded-xl ring-1 ring-slate-700" style={comparisonStyle}>
                    {beforeUrl ? (
                      <>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={beforeUrl} alt="Original product photo" className="absolute inset-0 h-full w-full bg-slate-900 object-contain" />
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={afterUrl}
                          alt="Generated ad creative"
                          className="absolute inset-0 h-full w-full bg-slate-900 object-contain"
                          style={{ clipPath: `inset(0 0 0 ${compareValue}%)` }}
                        />
                        <div
                          className="pointer-events-none absolute inset-y-0 z-10 w-0.5 bg-white/90 shadow-[0_0_16px_rgba(255,255,255,.7)]"
                          style={{ left: `${compareValue}%` }}
                        >
                          <span className="absolute left-1/2 top-1/2 flex h-10 w-10 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-slate-950/80 text-[10px] font-bold text-white">
                            ↔
                          </span>
                        </div>
                        <span className="absolute left-3 top-3 z-20 rounded-full bg-slate-950/75 px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider text-slate-200">
                          Before
                        </span>
                        <span className="absolute right-3 top-3 z-20 rounded-full bg-emerald-400/90 px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider text-slate-950">
                          After
                        </span>
                        <input
                          aria-label="Before and after comparison"
                          type="range"
                          min={0}
                          max={100}
                          value={compareValue}
                          disabled={busy}
                          onChange={(event) => setCompareValue(Number(event.target.value))}
                          className="compare-range absolute inset-0 z-20 h-full w-full cursor-ew-resize disabled:cursor-default"
                        />
                      </>
                    ) : (
                      <>
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={afterUrl}
                          alt="Generated ad creative"
                          className="absolute inset-0 h-full w-full bg-slate-900 object-contain"
                        />
                        <span className="absolute left-3 top-3 z-20 rounded-full bg-slate-950/75 px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider text-slate-200">
                          Finished ad
                        </span>
                      </>
                    )}
                    {busy && (
                      <div
                        className="absolute inset-0 z-30 flex flex-col items-center justify-center gap-2.5 bg-slate-950/65 px-4 text-center backdrop-blur-sm"
                        role="status"
                        aria-live="polite"
                      >
                        <span className="h-9 w-9 animate-spin rounded-full border-2 border-emerald-400/30 border-t-emerald-400" />
                        <p className="text-xs font-semibold text-emerald-200">Creating a new version…</p>
                        <p className="max-w-xs text-[11px] leading-relaxed text-slate-300">
                          {PROGRESS_STEPS[stepIndex]}
                        </p>
                      </div>
                    )}
                    {previewStale && (
                      <div
                        role="alert"
                        className="absolute inset-0 z-40 flex flex-col items-center justify-center gap-2 bg-slate-950/75 px-5 text-center backdrop-blur-[1px]"
                      >
                        <span className="flex h-10 w-10 items-center justify-center rounded-full border border-red-400/40 bg-red-500/15 text-lg font-bold text-red-300">
                          !
                        </span>
                        <p className="text-xs font-semibold text-white">Latest generation failed</p>
                        <p className="max-w-xs text-[11px] leading-relaxed text-red-200">{error}</p>
                        <p className="text-[10px] font-medium uppercase tracking-[.14em] text-slate-400">
                          Showing previous result
                        </p>
                        <button
                          type="button"
                          onClick={handleGenerate}
                          disabled={busy}
                          className={`${focusRing} mt-1 inline-flex items-center gap-1.5 rounded-lg bg-emerald-400 px-3 py-1.5 text-[11px] font-bold text-slate-950 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-60`}
                        >
                          <IconRefresh />
                          Try again
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>

            {result && (
              <div className="mt-3 space-y-3">
                <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-medium text-slate-300">
                  <span className="rounded-full border border-slate-700/80 bg-slate-900/60 px-2.5 py-1">
                    {result.template_label || TEMPLATE_LABELS[result.template ?? ""] || "Custom template"}
                  </span>
                  {result.width && result.height && (
                    <span className="rounded-full border border-slate-700/80 bg-slate-900/60 px-2.5 py-1 tabular-nums">
                      {result.width} × {result.height} px
                    </span>
                  )}
                  <span
                    className={`rounded-full border px-2.5 py-1 ${
                      result.mode === "generated_lifestyle"
                        ? "border-amber-400/30 bg-amber-400/10 text-amber-200"
                        : "border-emerald-400/30 bg-emerald-400/10 text-emerald-200"
                    }`}
                  >
                    {result.mode === "generated_lifestyle" ? "Lifestyle mode" : "Studio mode"}
                  </span>
                  {result.identity?.authoritative_brand && (
                    <span className="rounded-full border border-slate-700/80 bg-slate-900/60 px-2.5 py-1">
                      Brand · <span className="font-semibold text-slate-100">{result.identity.authoritative_brand}</span>
                    </span>
                  )}
                </div>

                {result.mode === "generated_lifestyle" && (
                  <div className="rounded-xl border border-amber-400/25 bg-amber-400/[0.07] px-3 py-2.5 text-[11px] leading-relaxed text-amber-100/90">
                    AI lifestyle background detected. The product cutout is preserved, but generated context can differ
                    from the original product — review before publishing.
                  </div>
                )}

                {exportLinks.length > 0 && (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                        Exports
                      </p>
                      <span className="text-[10px] text-slate-500">
                        PNG · JPG{result.high_res_url || result.high_res_jpeg_url ? " · High-res" : ""}
                      </span>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {exportLinks.map((item) => {
                        const key = item.format;
                        const extension = exportExtension(item);
                        const busyItem = downloadingKey === key;
                        return (
                          <button
                            key={`${key}-${item.url}`}
                            type="button"
                            disabled={isDownloading || busy}
                            onClick={() =>
                              downloadExport(
                                item.url,
                                `ad-bloom-${jobId || Date.now()}-${item.format}.${extension}`,
                                key,
                              )
                            }
                            className={`${focusRing} inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/70 px-2.5 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:border-emerald-400/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-50`}
                          >
                            <IconDownload className="h-3.5 w-3.5" />
                            {busyItem ? "Preparing…" : item.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {result.identity?.brand_conflict_detected && (
                  <div className="rounded-xl border border-sky-400/25 bg-sky-400/[0.06] px-3 py-2.5 text-[11px] leading-relaxed text-sky-100/90">
                    Brand conflict checked: the visible product branding was treated as authoritative, and conflicting
                    names were removed from copy.
                  </div>
                )}

                {result.warnings && result.warnings.length > 0 && (
                  <div className="rounded-xl border border-amber-400/25 bg-amber-400/[0.07] px-3 py-2.5">
                    <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-amber-300">
                      Warnings
                    </p>
                    <ul className="mt-1.5 space-y-1 text-[11px] leading-relaxed text-amber-100/90">
                      {result.warnings.map((warning, index) => (
                        <li key={`${warning}-${index}`} className="flex gap-1.5">
                          <span aria-hidden="true">•</span>
                          <span>{warning}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.validation && (
                  <details className="group rounded-xl border border-slate-800 bg-slate-900/40 p-3">
                    <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2">
                      <span className="text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                        Quality validation
                      </span>
                      <span className="flex items-center gap-2 text-[11px]">
                        <span
                          className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                            result.validation.passed
                              ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-300"
                              : "border-red-400/30 bg-red-400/10 text-red-300"
                          }`}
                        >
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              result.validation.passed ? "bg-emerald-400" : "bg-red-400"
                            }`}
                          />
                          {result.validation.passed ? "Passed" : "Needs review"}
                        </span>
                        <span className="rounded-full border border-slate-700 bg-slate-900/70 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                          {Math.round(result.validation.score)}/100
                        </span>
                        <span className="text-[10px] text-slate-500 transition group-open:rotate-180" aria-hidden="true">
                          ▾
                        </span>
                      </span>
                    </summary>
                    {result.validation.errors.length > 0 && (
                      <ul className="mt-2 space-y-1 rounded-lg border border-red-400/20 bg-red-500/10 px-2.5 py-2 text-[11px] leading-relaxed text-red-200">
                        {result.validation.errors.map((item, index) => (
                          <li key={`${item}-${index}`}>{item}</li>
                        ))}
                      </ul>
                    )}
                    {result.validation.checks.length > 0 && (
                      <ul className="mt-2 grid gap-1.5 sm:grid-cols-2">
                        {result.validation.checks.map((check) => (
                          <li
                            key={check.id}
                            className="flex items-start gap-2 rounded-lg border border-slate-800/80 bg-slate-950/40 px-2.5 py-2"
                          >
                            <span
                              className={`mt-0.5 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full text-[8px] font-bold ${
                                check.status === "pass"
                                  ? "bg-emerald-400/20 text-emerald-300"
                                  : check.status === "warn"
                                    ? "bg-amber-400/20 text-amber-300"
                                    : "bg-red-400/20 text-red-300"
                              }`}
                              aria-hidden="true"
                            >
                              {check.status === "pass" ? "✓" : check.status === "warn" ? "!" : "×"}
                            </span>
                            <span className="min-w-0">
                              <span className="block text-[11px] font-medium text-slate-200">{check.label}</span>
                              <span className="mt-0.5 block break-words text-[10px] leading-relaxed text-slate-500">
                                {check.detail}
                              </span>
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </details>
                )}
              </div>
            )}

            {result && (
              <>
                <div className="mt-5 flex flex-wrap items-end justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold tracking-tight text-white">Copy &amp; offer details</h3>
                    <p className="mt-0.5 text-xs text-slate-400">Edit the words freely. Image changes need Regenerate.</p>
                  </div>
                  {hasCopyEdits && (
                    <button
                      type="button"
                      onClick={resetCopyEdits}
                      disabled={busy}
                      className={`${focusRing} inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/60 px-2.5 py-1.5 text-[11px] font-semibold text-slate-200 transition hover:border-emerald-400/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-50`}
                    >
                      <IconRefresh className="h-3.5 w-3.5" />
                      Reset edits
                    </button>
                  )}
                </div>

                <div className="mt-3 grid gap-4 xl:grid-cols-2">
                  <CopyCard
                    title="Headline & caption"
                    edited={Boolean(result) && (headline !== (result.headline ?? "") || caption !== (result.caption ?? ""))}
                    copied={copiedKey === "copy-block"}
                    disabled={busy}
                    onCopy={() => copyToClipboard("copy-block", `${displayHeadline}\n\n${displayCaption}`)}
                  >
                    <label className="block">
                      <span className="mb-1 flex items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                        <span>Headline</span>
                        <span className="font-mono font-normal normal-case tracking-normal text-slate-500">
                          {displayHeadline.length} chars
                        </span>
                      </span>
                      <input
                        aria-label="Ad headline"
                        dir="auto"
                        disabled={busy}
                        className={`${inputClass} font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50`}
                        value={displayHeadline}
                        onChange={(event) => setHeadline(event.target.value)}
                      />
                    </label>
                    <label className="mt-2.5 block">
                      <span className="mb-1 flex items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                        <span>Social caption</span>
                        <span className="font-mono font-normal normal-case tracking-normal text-slate-500">
                          {displayCaption.length} chars
                        </span>
                      </span>
                      <textarea
                        aria-label="Social caption"
                        dir="auto"
                        disabled={busy}
                        className={`${inputClass} min-h-[110px] resize-y disabled:cursor-not-allowed disabled:opacity-50`}
                        value={displayCaption}
                        onChange={(event) => setCaption(event.target.value)}
                      />
                    </label>
                    {result.supporting_text && (
                      <div className="mt-2.5 rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-2">
                        <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-slate-500">
                          Supporting line on ad
                        </p>
                        <p dir="auto" className="mt-1 text-[11px] leading-relaxed text-slate-300">
                          {result.supporting_text}
                        </p>
                      </div>
                    )}
                    {result.key_selling_points && result.key_selling_points.length > 0 && (
                      <div className="mt-2.5">
                        <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-slate-500">
                          Key selling points
                        </p>
                        <div className="mt-1.5 flex flex-wrap gap-1.5">
                          {result.key_selling_points.map((point) => (
                            <span
                              key={point}
                              className="rounded-full border border-emerald-400/20 bg-emerald-400/[0.07] px-2.5 py-1 text-[10px] text-emerald-100/90"
                            >
                              {point}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </CopyCard>

                  {result.professional_description && (
                    <CopyCard
                      title="Product description"
                      edited={professionalDescription !== (result.professional_description ?? "")}
                      copied={copiedKey === "description"}
                      disabled={busy}
                      onCopy={() => copyToClipboard("description", displayDescription)}
                    >
                      <label className="block">
                        <span className="mb-1 flex items-center justify-between gap-2 text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                          <span>Description</span>
                          <span className="font-mono font-normal normal-case tracking-normal text-slate-500">
                            {displayDescription.length} chars
                          </span>
                        </span>
                        <textarea
                          aria-label="Professional description"
                          dir="auto"
                          disabled={busy}
                          className={`${inputClass} min-h-[168px] resize-y disabled:cursor-not-allowed disabled:opacity-50`}
                          value={displayDescription}
                          onChange={(event) => setProfessionalDescription(event.target.value)}
                          placeholder="Refine the product description…"
                        />
                      </label>
                    </CopyCard>
                  )}

                  {(displayHashtags.length > 0 || displayKeywords.length > 0) && (
                    <CopyCard
                      title="Hashtags & SEO keywords"
                      copied={copiedKey === "tags"}
                      disabled={busy}
                      onCopy={() => copyToClipboard("tags", [...displayHashtags, ...displayKeywords].join(" "))}
                    >
                      {displayHashtags.length > 0 && (
                        <div>
                          <p className="mb-2 text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                            Hashtags
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            {displayHashtags.map((tag) => (
                              <button
                                key={tag}
                                type="button"
                                disabled={busy}
                                onClick={() => copyToClipboard(`tag-${tag}`, tag)}
                                className={`${focusRing} rounded-full border border-emerald-400/25 bg-emerald-400/10 px-2.5 py-1 text-xs text-emerald-200 transition hover:bg-emerald-400/20 disabled:cursor-not-allowed disabled:opacity-50`}
                              >
                                {tag}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                      {displayKeywords.length > 0 && (
                        <div className={displayHashtags.length > 0 ? "mt-4" : ""}>
                          <p className="mb-2 text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                            SEO keywords
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            {displayKeywords.map((keyword) => (
                              <button
                                key={keyword}
                                type="button"
                                disabled={busy}
                                onClick={() => copyToClipboard(`keyword-${keyword}`, keyword)}
                                className={`${focusRing} rounded-full border border-sky-400/25 bg-sky-400/10 px-2.5 py-1 text-xs text-sky-200 transition hover:bg-sky-400/20 disabled:cursor-not-allowed disabled:opacity-50`}
                              >
                                {keyword}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </CopyCard>
                  )}

                  <div className={`${subPanelClass} flex flex-col justify-between`}>
                    <div>
                      <div className="flex items-center justify-between gap-3">
                        <p className="text-[10px] font-semibold uppercase tracking-[.14em] text-slate-400">
                          Pricing snapshot
                        </p>
                        {(discountPercent !== null || result.discount_badge) && (
                          <span className="rounded-full bg-amber-400/15 px-2.5 py-1 text-[11px] font-bold text-amber-300">
                            {result.discount_badge || `${discountPercent}% OFF`}
                          </span>
                        )}
                      </div>
                      <div className="mt-3 flex flex-wrap items-end gap-x-4 gap-y-2">
                        <div>
                          <p className="text-[10px] font-semibold uppercase tracking-[.12em] text-slate-500">
                            Discounted price
                          </p>
                          <p className="mt-0.5 text-2xl font-bold tabular-nums tracking-tight text-emerald-300">
                            {currency} {Number(discountedPrice || result.discounted_price || 0).toLocaleString()}
                          </p>
                        </div>
                        {Number(originalPrice) > Number(discountedPrice || result.discounted_price || 0) && (
                          <div>
                            <p className="text-[10px] font-semibold uppercase tracking-[.12em] text-slate-500">
                              Original price
                            </p>
                            <p className="mt-0.5 pb-1 text-sm tabular-nums text-slate-400 line-through">
                              {currency} {Number(originalPrice).toLocaleString()}
                            </p>
                          </div>
                        )}
                      </div>
                    </div>
                    <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3 text-[11px] text-slate-400">
                      <span className="rounded-full border border-slate-700/80 bg-slate-900/60 px-2.5 py-1">
                        CTA · <span className="font-semibold text-slate-200">{result.cta || "Shop Now"}</span>
                      </span>
                      {result.badge && (
                        <span className="rounded-full border border-slate-700/80 bg-slate-900/60 px-2.5 py-1">
                          Badge · <span className="font-semibold text-slate-200">{result.badge}</span>
                        </span>
                      )}
                    </div>
                  </div>
                </div>
                <p className="mt-3 text-xs text-slate-400">
                  Editing these fields changes the copy only — use Regenerate to rebuild the image.
                </p>
              </>
            )}
          </section>
        </div>
      </div>

      <div
        className={`fixed inset-x-0 bottom-0 z-40 border-t border-slate-800 bg-ink-950/95 px-4 pt-2.5 backdrop-blur ${
          mobileTyping ? "hidden" : "lg:hidden"
        }`}
        style={{ paddingBottom: "calc(0.625rem + env(safe-area-inset-bottom))" }}
      >
        <div className="mx-auto max-w-xl">
          <p className="mb-2 text-center text-[11px] font-medium text-slate-400" role="status" aria-live="polite">
            {busy ? PROGRESS_STEPS[stepIndex] : readiness}
          </p>
          {busy && (
            <div className="mb-2 h-1 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-emerald-400 to-teal-400 transition-all duration-700"
                style={{ width: `${18 + stepIndex * 19}%` }}
              />
            </div>
          )}
          <div className="flex items-center gap-2">
            {result && !busy && (
              <button
                type="button"
                onClick={scrollToResult}
                className={`${focusRing} inline-flex shrink-0 items-center justify-center rounded-xl border border-emerald-400/40 bg-emerald-400/10 px-3.5 py-3 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-400/20`}
              >
                View result
              </button>
            )}
            {busy ? (
              <button
                type="button"
                onClick={cancelGeneration}
                className={`${focusRing} flex-1 rounded-xl border border-slate-700 bg-slate-800/80 px-4 py-3 text-sm font-bold text-slate-200 transition hover:bg-slate-700`}
              >
                Cancel request
              </button>
            ) : (
              <button
                type="button"
                onClick={handleGenerate}
                className={`${focusRing} relative flex flex-1 items-center justify-center gap-2 overflow-hidden rounded-xl bg-gradient-to-r from-emerald-400 to-teal-500 px-4 py-3 text-sm font-bold text-slate-950 shadow-glow transition hover:brightness-110`}
              >
                <IconSpark className="h-4 w-4" />
                {generateLabel}
              </button>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}

function AddPhotoTile({ onClick, count, max }: { onClick: () => void; count: number; max: number }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={`Add more photos (${count} of ${max} selected)`}
      title="Add more photos"
      className={`${focusRing} group flex aspect-square flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-slate-600/80 bg-slate-900/35 px-1 text-center text-slate-400 transition hover:border-emerald-400/70 hover:bg-emerald-400/[0.07] hover:text-emerald-200`}
    >
      <span className="flex h-7 w-7 items-center justify-center rounded-full border border-slate-700 bg-slate-800/80 text-emerald-300 shadow-[0_0_18px_-8px_rgba(52,211,153,.8)] transition group-hover:scale-110 group-hover:border-emerald-400/50 group-hover:bg-emerald-400/10">
        <IconPlus className="h-3.5 w-3.5" />
      </span>
      <span className="text-[10px] font-semibold leading-tight">Add more</span>
      <span className="text-[9px] leading-none text-slate-500 transition group-hover:text-emerald-300/80">
        {count}/{max}
      </span>
    </button>
  );
}

function StyleArtifact({ kind }: { kind: StyleKey }) {
  if (kind === "auto") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <defs>
          <linearGradient id="artifact-auto" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#1e1b4b" />
            <stop offset="42%" stopColor="#7c3aed" />
            <stop offset="72%" stopColor="#db2777" />
            <stop offset="100%" stopColor="#fb923c" />
          </linearGradient>
        </defs>
        <rect width="120" height="64" fill="url(#artifact-auto)" />
        <circle cx="92" cy="10" r="24" fill="rgba(255,255,255,.14)" />
        <circle cx="18" cy="58" r="20" fill="rgba(255,255,255,.10)" />
        <path d="M60 15l3.4 9.1 9.1 3.4-9.1 3.4L60 40l-3.4-9.1-9.1-3.4 9.1-3.4L60 15Z" fill="#fff" opacity=".95" />
        <circle cx="88" cy="46" r="2" fill="#fff" opacity=".85" />
        <circle cx="32" cy="17" r="1.6" fill="#fff" opacity=".7" />
      </svg>
    );
  }

  if (kind === "luxury") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <rect width="120" height="64" fill="#12100c" />
        <rect x="8" y="7" width="104" height="50" fill="none" stroke="#d4af37" strokeOpacity=".65" strokeWidth="1.2" />
        <rect x="13" y="12" width="94" height="40" fill="none" stroke="#d4af37" strokeOpacity=".28" strokeWidth=".8" />
        <circle cx="60" cy="32" r="17" fill="rgba(212,175,55,.12)" />
        <path d="M60 19l13 15-13 11-13-11 13-15Z" fill="#d4af37" opacity=".9" />
        <path d="M60 24l8 10-8 7-8-7 8-10Z" fill="#12100c" opacity=".45" />
      </svg>
    );
  }

  if (kind === "premium_studio") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <defs>
          <linearGradient id="artifact-studio" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#d8cfc2" />
            <stop offset="100%" stopColor="#8a7765" />
          </linearGradient>
        </defs>
        <rect width="120" height="64" fill="url(#artifact-studio)" />
        <ellipse cx="60" cy="51" rx="36" ry="7" fill="#3b2f25" opacity=".35" />
        <rect x="38" y="39" width="44" height="8" rx="3" fill="#efe8df" opacity=".9" />
        <circle cx="60" cy="25" r="13" fill="#f8f3ec" opacity=".85" />
        <circle cx="60" cy="25" r="8" fill="#c9a45c" opacity=".75" />
      </svg>
    );
  }

  if (kind === "minimalist") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <rect width="120" height="64" fill="#f3efe7" />
        <rect x="8" y="8" width="104" height="48" fill="none" stroke="#3f3f46" strokeOpacity=".3" strokeWidth=".8" />
        <circle cx="60" cy="30" r="12" fill="none" stroke="#3f3f46" strokeOpacity=".5" strokeWidth="1.1" />
        <line x1="60" y1="24" x2="60" y2="36" stroke="#3f3f46" strokeOpacity=".45" strokeWidth="1" />
        <line x1="54" y1="30" x2="66" y2="30" stroke="#3f3f46" strokeOpacity=".45" strokeWidth="1" />
        <line x1="38" y1="48" x2="82" y2="48" stroke="#3f3f46" strokeOpacity=".35" strokeWidth="1.4" />
      </svg>
    );
  }

  if (kind === "ecommerce") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <rect width="120" height="64" fill="#eef2f7" />
        <rect x="60" y="7" width="53" height="50" rx="5" fill="#ffffff" stroke="#cbd5e1" strokeWidth=".8" />
        <rect x="66" y="15" width="28" height="3" rx="1.5" fill="#1e293b" opacity=".7" />
        <rect x="66" y="23" width="38" height="2" rx="1" fill="#64748b" opacity=".5" />
        <rect x="66" y="30" width="20" height="4" rx="2" fill="#2563eb" opacity=".7" />
        <rect x="66" y="42" width="34" height="8" rx="4" fill="#0f172a" opacity=".85" />
        <rect x="15" y="22" width="32" height="24" rx="5" fill="#cbd5e1" opacity=".8" />
        <circle cx="31" cy="34" r="8" fill="#64748b" opacity=".45" />
      </svg>
    );
  }

  if (kind === "bold_promo") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <rect width="120" height="64" fill="#dc2626" />
        <path d="M-8 50L128 12v20L-8 68Z" fill="#fde047" opacity=".95" />
        <circle cx="92" cy="16" r="17" fill="#fef08a" stroke="#fff" strokeWidth="1.5" />
        <text x="92" y="21" textAnchor="middle" fontSize="12" fontWeight="800" fill="#b91c1c">-30%</text>
        <rect x="14" y="14" width="38" height="6" rx="2" fill="#fff" opacity=".95" />
        <rect x="14" y="25" width="24" height="4" rx="2" fill="#fecaca" opacity=".95" />
      </svg>
    );
  }

  if (kind === "seasonal") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <rect width="120" height="64" fill="#062b22" />
        <circle cx="18" cy="12" r="24" fill="#f59e0b" opacity=".18" />
        <circle cx="104" cy="54" r="26" fill="#10b981" opacity=".2" />
        <rect x="8" y="7" width="104" height="50" fill="none" stroke="#d4af37" strokeOpacity=".65" strokeWidth="1.1" />
        <circle cx="92" cy="17" r="3" fill="#fde68a" />
        <circle cx="30" cy="48" r="2" fill="#fde68a" opacity=".8" />
        <path d="M60 22l2.2 7.4L70 32l-7.8 2.4L60 42l-2.2-7.6L50 32l7.8-2.6L60 22Z" fill="#fde68a" opacity=".95" />
      </svg>
    );
  }

  if (kind === "social") {
    return (
      <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
        <defs>
          <linearGradient id="artifact-social" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#7c3aed" />
            <stop offset="55%" stopColor="#db2777" />
            <stop offset="100%" stopColor="#fb923c" />
          </linearGradient>
        </defs>
        <rect width="120" height="64" fill="url(#artifact-social)" />
        <circle cx="92" cy="44" r="22" fill="rgba(255,255,255,.16)" />
        <circle cx="24" cy="16" r="12" fill="rgba(255,255,255,.14)" />
        <rect x="36" y="24" width="48" height="14" rx="7" fill="#fff" opacity=".92" />
        <circle cx="60" cy="31" r="4" fill="#db2777" />
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 120 64" preserveAspectRatio="xMidYMid slice" className="h-full w-full" aria-hidden="true">
      <defs>
        <linearGradient id="artifact-lifestyle" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#bae6fd" />
          <stop offset="55%" stopColor="#fde68a" />
          <stop offset="100%" stopColor="#86a36b" />
        </linearGradient>
      </defs>
      <rect width="120" height="64" fill="url(#artifact-lifestyle)" />
      <circle cx="94" cy="14" r="10" fill="#fef3c7" opacity=".95" />
      <path d="M0 42Q30 28 62 42T120 36V64H0Z" fill="#4d7c4b" opacity=".85" />
      <path d="M0 52Q38 40 74 52T120 47V64H0Z" fill="#365f3b" opacity=".95" />
      <rect x="44" y="27" width="32" height="20" rx="5" fill="#fff7ed" opacity=".8" />
    </svg>
  );
}

function SectionLabel({ step, title, hint }: { step: string; title: string; hint?: string }) {
  return (
    <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
      <p className="text-[11px] font-semibold uppercase tracking-[.16em] text-slate-300">
        <span className="mr-2 font-mono text-emerald-400/90">{step}</span>
        {title}
      </p>
      {hint && <span className="text-[10px] text-slate-400">{hint}</span>}
    </div>
  );
}

function CopyCard({
  title,
  copied,
  onCopy,
  edited = false,
  disabled = false,
  children,
}: {
  title: string;
  copied: boolean;
  onCopy: () => void;
  edited?: boolean;
  disabled?: boolean;
  children: React.ReactNode;
}) {
  return (
    <div className={subPanelClass}>
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <h3 className="truncate text-xs font-semibold uppercase tracking-[.12em] text-slate-300">{title}</h3>
          {edited && (
            <span className="shrink-0 rounded-full border border-amber-400/30 bg-amber-400/10 px-2 py-0.5 text-[9px] font-semibold uppercase tracking-wider text-amber-300">
              Edited
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onCopy}
          disabled={disabled}
          className={`${focusRing} inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${
            copied
              ? "border-emerald-400/40 bg-emerald-400/15 text-emerald-300"
              : "border-slate-700 bg-slate-800/60 text-slate-300 hover:border-emerald-400/40"
          }`}
        >
          {copied ? <IconCheck /> : <IconCopy />}
          {copied ? "Copied!" : "Copy"}
        </button>
      </div>
      {children}
    </div>
  );
}
