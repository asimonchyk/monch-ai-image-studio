import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import "./index.css";
import { Layout } from "./components/Layout";
import { Dashboard } from "./pages/Dashboard";
import { Generate } from "./pages/Generate";
import { Upscale } from "./pages/Upscale";
import { Enhance } from "./pages/Enhance";
import { Editor } from "./pages/Editor";
import { Models } from "./pages/Models";
import { HistoryPage } from "./pages/History";
import { SettingsPage } from "./pages/Settings";

const router = createBrowserRouter([
  {
    path: "/",
    element: <Layout />,
    children: [
      { index: true, element: <Dashboard /> },
      { path: "generate", element: <Generate /> },
      { path: "upscale", element: <Upscale /> },
      { path: "enhance", element: <Enhance /> },
      { path: "editor", element: <Editor /> },
      { path: "models", element: <Models /> },
      { path: "history", element: <HistoryPage /> },
      { path: "settings", element: <SettingsPage /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
);
