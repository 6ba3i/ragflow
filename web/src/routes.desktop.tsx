/*
 *  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

import { Navigate } from 'react-router';
import { QueryPreservingNavigate } from './components/query-preserving-navigate';
import { buildRouter, Routes, type LazyRouteConfig } from './routes-base';

export { Routes };

const harnessHome = import.meta.env.VITE_HARNESS_HOME !== 'false';
const routeConfigOptions = [
  {
    path: '/document/:id',
    Component: () => import('@/pages/document-viewer'),
    layout: false,
  },
  {
    path: '/*',
    Component: () => import('@/pages/404'),
    layout: false,
  },
  {
    path: Routes.Chat + '/:id',
    Component: () => import('@/pages/next-chats/chat'),
  },
  {
    path: `${Routes.UserSetting}${Routes.Api}`,
    Component: () => import('@/pages/user-setting/setting-api'),
    layout: false,
  },
  {
    path: Routes.UserSetting,
    Component: () => import('@/pages/user-setting'),
    layout: false,
    children: [
      {
        path: Routes.UserSetting,
        element: <Navigate to={`${Routes.UserSetting}/profile`} replace />,
      },
      {
        path: `${Routes.UserSetting}/profile`,
        Component: () => import('@/pages/user-setting/profile'),
      },
      {
        path: `${Routes.UserSetting}${Routes.Preferences}`,
        Component: () => import('@/pages/user-setting/preferences'),
      },
      {
        path: `${Routes.UserSetting}${Routes.Model}`,
        element: (
          <QueryPreservingNavigate
            to={`${Routes.Integrations}${Routes.Model}`}
          />
        ),
      },
      {
        path: `${Routes.UserSetting}${Routes.Mcp}`,
        element: (
          <QueryPreservingNavigate to={`${Routes.Integrations}${Routes.Mcp}`} />
        ),
      },
    ],
  },
  {
    path: Routes.Root,
    Component: !harnessHome
      ? () => import('@/layouts/root-layout')
      : () => import('@/pages/harness-demo'),
    children: [
      ...(!harnessHome
        ? [{ index: true, element: <Navigate to={Routes.Datasets} replace /> }]
        : [
            { index: true, element: null },
            { path: Routes.HarnessDemo, element: null },
            {
              path: Routes.HarnessDemo + '/profile',
              Component: () => import('@/pages/user-setting/profile'),
            },
            { path: Routes.HarnessDemo + '/memory', element: null },
            { path: Routes.HarnessDemo + '/context', element: null },
            { path: Routes.HarnessDemo + '/harnesses', element: null },
            {
              path: Routes.HarnessDemo + Routes.Preferences,
              Component: () => import('@/pages/user-setting/preferences'),
            },
          ]),
      {
        Component: () => import('@/layouts/nav-group-layout'),
        children: [
          {
            path: Routes.Datasets,
            Component: () => import('@/pages/datasets'),
          },
          {
            path: Routes.Memories,
            Component: () => import('@/pages/memories'),
          },
        ],
      },
      {
        path: Routes.DatasetBase,
        Component: () => import('@/pages/dataset'),
        children: [
          {
            path: `${Routes.Dataset}/:id`,
            Component: () => import('@/pages/dataset/dataset'),
          },
          {
            path: `${Routes.DatasetBase}${Routes.DatasetTesting}/:id`,
            Component: () => import('@/pages/dataset/testing'),
          },
          {
            path: `${Routes.DatasetBase}${Routes.KnowledgeGraph}/:id`,
            Component: () => import('@/pages/dataset/knowledge-graph'),
          },
          {
            path: `${Routes.DatasetBase}${Routes.DataSetOverview}/:id`,
            Component: () => import('@/pages/dataset/dataset-overview'),
          },
          {
            path: `${Routes.DatasetBase}${Routes.DataSetSetting}/:id`,
            Component: () => import('@/pages/dataset/setting'),
          },
          {
            path: `${Routes.DatasetBase}${Routes.Compilation}/:id`,
            Component: () => import('@/pages/dataset/compilation'),
          },
        ],
      },
      {
        path: `${Routes.ParsedResult}/chunks`,
        Component: () => import('@/pages/chunk'),
      },
      {
        Component: () => import('@/layouts/nav-group-layout'),
        children: [
          {
            path: Routes.Chats,
            Component: () => import('@/pages/next-chats'),
          },
          {
            path: Routes.Searches,
            Component: () => import('@/pages/next-searches'),
          },
        ],
      },
      {
        path: `${Routes.Search}/:id`,
        layout: false,
        Component: () => import('@/pages/next-search'),
      },
      {
        path: Routes.Memory,
        Component: () => import('@/pages/memory'),
        children: [
          {
            path: `${Routes.Memory}/${Routes.MemoryMessage}/:id`,
            Component: () => import('@/pages/memory/memory-message'),
          },
          {
            path: `${Routes.Memory}/${Routes.MemorySetting}/:id`,
            Component: () => import('@/pages/memory/memory-setting'),
          },
        ],
      },
      {
        path: Routes.Integrations,
        element: (
          <Navigate to={`${Routes.Integrations}${Routes.Model}`} replace />
        ),
      },
      {
        Component: () => import('@/layouts/settings-page-layout'),
        children: [
          {
            path: `${Routes.Integrations}${Routes.Model}`,
            Component: () => import('@/pages/user-setting/setting-model'),
          },
          {
            path: `${Routes.Integrations}${Routes.Mcp}`,
            Component: () => import('@/pages/user-setting/mcp'),
          },
        ],
      },
    ],
  },
  {
    path: `${Routes.SearchShare}`,
    Component: () => import('@/pages/next-search/share'),
  },
] as unknown as LazyRouteConfig[];

const routers = buildRouter(routeConfigOptions);

export { routers };
