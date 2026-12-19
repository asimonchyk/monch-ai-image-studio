import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, type ImageRec } from "./api";

/** Source image selection that follows the ?image=<id> query parameter. */
export function useSourceImage() {
  const [params, setParams] = useSearchParams();
  const id = params.get("image");
  const [img, setImg] = useState<ImageRec | null>(null);

  useEffect(() => {
    if (!id) {
      setImg(null);
      return;
    }
    if (img?.id === id) return;
    api.get<ImageRec>(`/images/${id}`).then(setImg).catch(() => setImg(null));
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps

  const choose = (rec: ImageRec | null) => {
    setImg(rec);
    setParams(rec ? { image: rec.id } : {}, { replace: true });
  };
  return [img, choose] as const;
}
